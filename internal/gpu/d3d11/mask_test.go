//go:build windows

package d3d11

import (
	"runtime"
	"testing"

	"github.com/egoist/mygo/internal/gpu"
	"github.com/egoist/mygo/internal/gpu/gputest"
	"github.com/egoist/mygo/internal/scene"
)

func TestMaskBatch(t *testing.T) {
	var b gpu.Builder
	glyph := gpu.Instance{Params: [4]float32{2, 0, 5}, Transform0: [4]float32{1, .1, 0, 1}}
	// Only the instances inside the batch count, including the last one.
	b.Instances = []gpu.Instance{{Params: [4]float32{4}}, glyph, {}, {Params: [4]float32{1}}, glyph}
	bt := gpu.Batch{Start: 1, Count: 4, ClipMask: 1}
	if !maskBatch(&b, &bt) {
		t.Fatal("rejected affine gradient masks joined with a fill and shadow")
	}
	for _, tc := range []struct {
		name string
		in   gpu.Instance
	}{
		{"gradient fill", gpu.Instance{Params: [4]float32{0, 0, 1}}},
		{"transformed fill", gpu.Instance{Transform0: glyph.Transform0}},
		{"transformed shadow", gpu.Instance{Params: [4]float32{1}, Transform0: glyph.Transform0}},
		{"color glyph", gpu.Instance{Params: [4]float32{3}}},
		{"image", gpu.Instance{Params: [4]float32{4}}},
		{"subpixel", gpu.Instance{Params: [4]float32{5}}},
		{"unknown", gpu.Instance{Params: [4]float32{7}}},
	} {
		b.Instances[4] = tc.in
		if maskBatch(&b, &bt) {
			t.Errorf("accepted %s", tc.name)
		}
	}
	for i := range 3 {
		b.Instances[4] = glyph
		b.Instances[4].Transform2[i] = 1
		if maskBatch(&b, &bt) {
			t.Errorf("accepted projective component %d", i)
		}
	}
	b.Instances[4] = glyph
	for _, other := range []gpu.Batch{{Hole: true}, {Effect: &scene.Effect{}}, {Shader: &scene.EffectOp{}}, {Backdrop: 1}} {
		other.Start, other.Count = bt.Start, bt.Count
		if maskBatch(&b, &other) {
			t.Errorf("accepted special batch %+v", other)
		}
	}
}

func maskScene() *scene.Scene {
	s := gputest.OpaqueScene(280, 180)
	box := scene.Rect{X: 42, Y: 120, W: 18, H: 16}
	s.Ops = []scene.Op{
		{Kind: scene.OpShadow, Rect: box, Blur: 2, Color: scene.Color{A: 160}},
		{Kind: scene.OpFill, Rect: box, Radii: [4]float32{3, 4, 5, 6}, Color: scene.Color{B: 240, A: 180}},
		{Kind: scene.OpGlyphs, End: 3, Transform: scene.Scaling(.96, .96), Paint: scene.PaintOklab,
			Gradient: [4]float32{40, 120, 88, 136}, Color: scene.Color{R: 255, A: 255}, Color2: scene.Color{G: 255, A: 200}},
	}
	return s
}

// TestMaskShader compares the same joined batch with the full shader,
// including sampleGlyphArea for a small scale and 4x4 coverage for rotation.
func TestMaskShader(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	s := maskScene()
	r := newRendererFor(t, s)
	d := r.dev
	defer func() {
		r.Release()
		if d.general.shader != 0 || d.mask.shader != 0 {
			t.Error("device kept its shaders")
		}
	}()
	if d.general.shader != 0 || d.mask.shader != 0 {
		t.Fatal("created pixel shaders before the first batch")
	}
	ref := newRendererFor(t, s)
	defer ref.Release()
	ref.b.NoClasses = true
	var mask, full uintptr
	for i, xf := range []scene.Affine{scene.Scaling(.96, .96), scene.Rotation(-4), {}} {
		s.Ops[2].Transform = xf
		if err := r.draw(s); err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			mask = d.mask.shader
			if mask == 0 || d.general.shader != 0 || len(r.pipes) != 1 || r.pipes[0].ps != mask {
				t.Fatalf("expected only the mask shader for %+v", r.b.Batches)
			}
		}
		if r.pipes[0].ps != mask || r.batchKey(0) != uint64(mask)<<1 {
			t.Fatal("damage tracking and drawing must both use the mask shader")
		}
		got, _ := r.readBack(t)
		if err := ref.draw(s); err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			full = d.general.shader
		}
		if full == 0 || full == mask || d.general.shader != full || d.mask.shader != mask || ref.dev != d {
			t.Fatal("did not share both shaders across draws")
		}
		want, _ := ref.readBack(t)
		if n, most, at := diffStats(got, want, s.Width); n != 0 && (r.Software() || most > 1) {
			t.Errorf("transform %d: %d bytes differ by up to %d at %v", i, n, most, at)
		}
	}
	s.Ops[2].Transform = scene.Projective(1, 0, 0, 1, 0, 0, .001, 0)
	if err := r.draw(s); err != nil {
		t.Fatal(err)
	}
	if i := len(r.pipes) - 1; r.pipes[i].ps != full || r.batchKey(i) != uint64(full)<<1 {
		t.Error("perspective did not use the shared full shader")
	}
}

func TestMaskShaderFailure(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	s := maskScene()
	r := newRendererFor(t, s)
	defer r.Release()
	r.dev.mask.code = nil // as after a failed CreatePixelShader
	if err := r.draw(s); err != nil {
		t.Fatal(err)
	}
	if r.dev.general.shader == 0 || r.pipes[0].ps != r.dev.general.shader {
		t.Fatal("missing fallback after mask shader failure")
	}
}

func TestGeneralShaderFailure(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	s := maskScene()
	r := newRendererFor(t, s)
	defer r.Release()
	r.dev.mask.code, r.dev.general.code = nil, nil
	if err := r.draw(s); err == nil {
		t.Fatal("silently skipped a batch without either shader")
	}
}
