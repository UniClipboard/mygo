//go:build linux && !android && (amd64 || arm64 || loong64)

package vulkan

import (
	"bytes"
	"testing"

	"github.com/egoist/mygo/internal/gpu"
	"github.com/egoist/mygo/internal/gpu/gputest"
	"github.com/egoist/mygo/internal/scene"
)

func TestGeneralClasses(t *testing.T) {
	glyph := gpu.Instance{Params: [4]float32{2, 0, 5}, Transform0: [4]float32{1, .2, 0, 1}}
	plain := glyph
	plain.Transform0[3] = 0
	// A second general batch can widen the pipeline of the first. The
	// specialized batch in between and the instance before it do not count.
	batches := []gpu.Batch{{Start: 1, Count: 1}, {Start: 2, Count: 1, Class: gpu.ClassImage}, {Start: 3, Count: 2}}
	image := gpu.Instance{Params: [4]float32{4}}
	for _, tc := range []struct {
		name        string
		first, last gpu.Instance
		want        uint32
	}{
		{"gradient", plain, image, plainGeneral},
		{"mask fill shadow", glyph, gpu.Instance{Params: [4]float32{1}}, maskGeneral},
		{"image", glyph, image, flatGeneral},
		{"color glyph", glyph, gpu.Instance{Params: [4]float32{3}}, flatGeneral},
		{"subpixel glyph", glyph, gpu.Instance{Params: [4]float32{5}}, flatGeneral},
		{"continuous image", glyph, gpu.Instance{Params: image.Params, Radii: [4]float32{0, 0, -1}}, general},
		{"continuous fill", glyph, gpu.Instance{Transform0: glyph.Transform0, Radii: [4]float32{0, -2}}, general},
		{"inner shadow", glyph, gpu.Instance{Params: [4]float32{1}, Inner: [4]float32{0, 0, 0, -4}}, general},
		{"rounded clip", glyph, gpu.Instance{Params: glyph.Params, ClipRadii: [4]float32{-3}}, general},
		{"masked clip", glyph, gpu.Instance{Params: glyph.Params, Transform1: [4]float32{0, 1, 0, 2}, ClipRadii: [4]float32{-3}}, maskGeneral},
		{"perspective", glyph, gpu.Instance{Transform2: [4]float32{.01}}, general},
		{"unknown", glyph, gpu.Instance{Params: [4]float32{7}}, general},
	} {
		if got := generalClasses(batches, []gpu.Instance{image, tc.first, image, {}, tc.last}); got != tc.want {
			t.Errorf("%s: got %b, want %b", tc.name, got, tc.want)
		}
	}
	for _, b := range []gpu.Batch{{Hole: true}, {Opaque: true}, {Effect: &scene.Effect{}}, {Shader: &scene.EffectOp{}}, {Backdrop: 1}, {Joined: 1<<gpu.ClassPlain | 1<<gpu.ClassShadow}} {
		if canNarrow(&b) {
			t.Errorf("narrowed special batch %+v", b)
		}
	}
	for classes, want := range map[uint32][8]uint32{
		plainGeneral: {0, 0, 1, 1, 1, 1, 1, 1},
		maskGeneral:  {1, 0, 1, 1, 1, 1, 0, 0},
		flatGeneral:  {1, 0, 1, 1, 1, 1, 1, 1},
	} {
		if got := specFor(pipeKey{classes: classes}); got != want {
			t.Errorf("classes %b: got %v, want %v", classes, got, want)
		}
	}
}

// TestGeneralPixels exercises the actual selected pipelines. Adding a
// transformed image changes the pipeline of the unchanged text, too.
func TestGeneralPixels(t *testing.T) {
	o, err := NewOffscreen()
	if err != nil {
		t.Skip(err)
	}
	defer o.Release()
	t.Log(o.Info())
	r := o.r
	s := gputest.OpaqueScene(280, 180)
	box := scene.Rect{X: 42, Y: 120, W: 18, H: 16}
	s.Ops = []scene.Op{
		{Kind: scene.OpShadow, Rect: box, Blur: 2, Color: scene.Color{A: 160}},
		{Kind: scene.OpFill, Rect: box, Radii: [4]float32{3, 4, 5, 6}, Color: scene.Color{B: 240, A: 180}},
		{Kind: scene.OpGlyphs, End: 3, Paint: scene.PaintOklab, Gradient: [4]float32{40, 120, 88, 136}, Color: scene.Color{R: 255, A: 255}, Color2: scene.Color{G: 255, A: 200}},
	}
	type frame struct {
		ops    []scene.Op
		pixels []byte
	}
	var frames []frame
	check := func(classes uint32) {
		t.Helper()
		got := render(t, o, s)
		key := pipeKey{format: formatB8G8R8A8Unorm, classes: classes, cont: classes == general}
		r.d.mu.Lock()
		want := r.d.pipelines[key]
		r.d.mu.Unlock()
		n := 0
		for i, b := range r.b.Batches {
			if canNarrow(&b) {
				n++
				if want == 0 || r.pipes[i] != want {
					t.Fatalf("batch %d: expected pipeline %+v", i, key)
				}
			}
		}
		if n == 0 {
			t.Fatal("no general batches")
		}
		frames = append(frames, frame{append([]scene.Op(nil), s.Ops...), got})
	}
	check(plainGeneral)
	s.Ops[2].Transform = scene.Rotation(-4)
	check(maskGeneral)
	s.Ops[2].Transform = scene.Scaling(.96, .96)
	check(maskGeneral)
	idx := s.AddImage(scene.NewImageRGBA(1, 1, []byte{240, 10, 30, 255}))
	s.Ops = append(s.Ops, scene.Op{Kind: scene.OpImage, Rect: scene.Rect{X: 200, Y: 20, W: 24, H: 24},
		ImageIdx: idx, Src: scene.Rect{W: 1, H: 1}, Transform: scene.Rotation(3)})
	check(flatGeneral)
	s.Ops = s.Ops[:3]
	s.Ops[1].Continuous = true
	check(general)
	s.Ops[1].Continuous = false
	s.Ops[2].Transform = scene.Projective(1, 0, 0, 1, 0, 0, .001, 0)
	check(general)

	// Draw the references last so the full pipeline is not already
	// available when testing the narrower ones.
	r.b.NoClasses = true
	for i, f := range frames {
		s.Ops = f.ops
		if !bytes.Equal(f.pixels, render(t, o, s)) {
			t.Errorf("frame %d differs from the full pipeline", i)
		}
	}
}

func TestGeneralPartialFrames(t *testing.T) {
	o := offscreen(t)
	s := gputest.OpaqueScene(280, 180)
	idx := s.AddImage(scene.NewImageRGBA(1, 1, []byte{240, 10, 30, 255}))
	s.Ops = []scene.Op{
		{Kind: scene.OpGlyphs, End: 3, Color: scene.Color{R: 255, A: 255}, Transform: scene.Rotation(-4)},
		{Kind: scene.OpImage, ImageIdx: idx, Rect: scene.Rect{X: 200, Y: 20, W: 24, H: 24}, Src: scene.Rect{W: 1, H: 1}, Transform: scene.Rotation(3)},
	}
	s.Ops = s.Ops[:1]
	n := partialFrames(t, o, s, false, 9, func(step int) string {
		s.Ops = s.Ops[:1+step%2]
		return "toggle a transformed image away from unchanged text"
	})
	if !noPartial && n == 0 {
		t.Fatal("no partial redraws")
	}
}

func TestGeneralReuse(t *testing.T) {
	const format = formatB8G8R8A8Unorm
	for _, classes := range []uint32{flatGeneral, general} {
		k := pipeKey{format: format, classes: classes, cont: classes == general}
		d := device{pipelines: map[pipeKey]uintptr{k: 1}}
		if p, err := d.batchGeneralPipe(maskGeneral); p != 1 || err != nil {
			t.Fatalf("did not reuse %+v: %v", k, err)
		}
	}
}

// TestGeneralFailure checks that failure is cached and the full pipeline
// is used on every subsequent draw. Neither pipeline may silently disappear.
func TestGeneralFailure(t *testing.T) {
	o, err := NewOffscreen()
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(o.Release)
	d := o.r.d
	real := d.vk.createGraphicsPipelines
	var calls int
	failing(t, &d.vk.createGraphicsPipelines, func(uintptr, [5]uintptr) uintptr {
		calls++
		return noMemory
	})
	if _, err := d.batchGeneralPipe(maskGeneral); err == nil || calls != 2 {
		t.Fatalf("expected both creations to fail, got %d calls, %v", calls, err)
	}
	d.vk.createGraphicsPipelines = real
	if p, known := d.pipelines[pipeKey{format: formatB8G8R8A8Unorm, classes: maskGeneral}]; !known || p != 0 {
		t.Fatal("failed specialization not remembered")
	}
	for range 2 {
		p, err := d.batchGeneralPipe(maskGeneral)
		if err != nil || p == 0 || p != d.pipelines[fallbackKey(formatB8G8R8A8Unorm, general, true, blendOver)] {
			t.Fatalf("missing full fallback: %v", err)
		}
	}
}
