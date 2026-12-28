package stft

import (
	"fmt"
	"slices"

	"github.com/tphakala/simd/c64"
	"github.com/tphakala/simd/f32"
)

// Analyzer is a streaming short-time analyzer for a fixed Config. It owns the
// analysis buffer and a resident simd plan, buffers fed samples into overlapping
// frames of FrameSize advancing by HopSize, and transforms each frame that
// completes. Framing is NoPad: frame f is the (n-hop)-overlapped window ending at
// the newest hop of input, with no implicit padding; a consumer that wants a
// centered or delayed start feeds its own leading zeros. An onFrame callback must
// not call Reset or any of the feed methods on the Analyzer that called it: the
// frame in progress is finished after the callback returns. Not safe for concurrent
// use; build one per stream and reuse it with Reset.
type Analyzer struct {
	p      *f32.STFTPlan
	window []float32
	n, hop int

	buf   []float32   // analysis buffer, len n; the next frame once fill == n
	fill  int         // samples currently in buf
	spec  []complex64 // per-frame Hermitian half-spectrum, reused; len is the bin limit, cap NumBins
	power []float32   // per-frame magnitude-squared, reused; len and cap as spec
}

// NewAnalyzer builds a streaming Analyzer for cfg. It validates cfg and returns
// an error wrapping ErrInvalidConfig for the first invalid field. The buffer
// starts empty; the first frame completes once FrameSize samples have been fed.
func NewAnalyzer(cfg Config) (*Analyzer, error) {
	rc, err := cfg.resolve()
	if err != nil {
		return nil, err
	}
	p, err := f32.NewSTFTPlan(rc.FrameSize)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidConfig, err)
	}
	bins := p.NumBins()
	return &Analyzer{
		p:      p,
		window: rc.buildWindow(),
		n:      rc.FrameSize,
		hop:    rc.HopSize,
		buf:    make([]float32, rc.FrameSize),
		spec:   make([]complex64, bins),
		power:  make([]float32, bins),
	}, nil
}

// FrameSize returns the transform size in samples.
func (a *Analyzer) FrameSize() int { return a.n }

// HopSize returns the frame advance in samples.
func (a *Analyzer) HopSize() int { return a.hop }

// NumBins returns FrameSize/2 + 1, the Hermitian half-spectrum length.
func (a *Analyzer) NumBins() int { return a.p.NumBins() }

// LimitBins makes Feed, FeedSpectrum and FeedPower compute and hand out only the
// first n bins of every frame, bit-identical to the same bins of the full row. It
// saves time for a consumer that reads only a low band. n must be in [1, NumBins()];
// any other value returns an error wrapping ErrInvalidConfig and changes nothing.
// The default is the full row, which LimitBins(NumBins()) restores. The limit
// applies from the next frame that completes, survives Reset and does not change
// NumBins. Do not limit an Analyzer whose spectrum is resynthesized: Inverse and
// Synthesizer.Add take the missing bins as zero, which low-passes the frame.
func (a *Analyzer) LimitBins(n int) error {
	if n < 1 || n > a.NumBins() {
		return fmt.Errorf("%w: LimitBins must be in [1, NumBins=%d], got %d", ErrInvalidConfig, a.NumBins(), n)
	}
	a.spec = a.spec[:n]
	a.power = a.power[:n]
	return nil
}

// NumFrames reports how many frames a whole-clip pass over a signal of signalLen
// samples completes under pad, so a streaming caller can size a matrix the same
// way a Plan caller does. For NoPad (the streaming framing) it is
// 1 + (signalLen-FrameSize)/HopSize (0 when shorter than a frame); for the
// centered modes it is 1 + signalLen/HopSize (0 when signalLen <= 0). It matches
// Plan.NumFrames, so streaming and whole-clip callers agree bin for bin, and it
// is the single frame-count formula shared with the mel and spectrogram producers.
func (a *Analyzer) NumFrames(signalLen int, pad PadMode) int {
	return a.p.NumFrames(signalLen, a.hop, pad.simd())
}

// Window returns the resolved analysis window. Do not mutate it.
func (a *Analyzer) Window() []float32 { return a.window }

// InFill returns how many samples are buffered toward the next frame. Between
// Feed calls it is in [0, FrameSize); it briefly equals FrameSize inside an
// onFrame callback, before the post-callback slide by HopSize. A frame completes
// and is emitted when a Feed fills this to FrameSize. A caller predicting how many
// frames a Feed will emit uses this: with InFill()+len(src) >= FrameSize, the
// count is 1 + (InFill()+len(src)-FrameSize)/HopSize.
func (a *Analyzer) InFill() int { return a.fill }

// Feed pushes src into the analysis buffer and, for every frame that completes,
// runs the windowed real-input transform and its magnitude-squared power, then
// calls onFrame with that frame's Hermitian half-spectrum and power, each NumBins
// long, or as long as LimitBins allows. Both slices are Analyzer-owned and valid
// only until onFrame returns; onFrame may modify spec in place (for example to
// apply a per-bin gain before Inverse), and nothing reads spec or power after it
// returns. Frames complete on hop boundaries; a Feed that does not complete a frame
// calls onFrame zero times. onFrame must not be nil. Allocation-free when onFrame
// does not allocate or let its arguments escape. A consumer that reads only one of
// the two should call FeedSpectrum or FeedPower, which skip the other.
func (a *Analyzer) Feed(src []float32, onFrame func(spec []complex64, power []float32)) {
	for {
		var ok bool
		if src, ok = a.next(src); !ok {
			return
		}
		a.p.RFFT(a.spec, a.buf, a.window)
		c64.AbsSq(a.power, a.spec)
		// Clipped, so a callback that reslices past the LimitBins limit panics instead
		// of reading bins this frame did not compute.
		onFrame(slices.Clip(a.spec), slices.Clip(a.power))
		a.slide()
	}
}

// FeedSpectrum is Feed without the magnitude-squared pass: it buffers, frames and
// transforms identically, and calls onFrame with the Hermitian half-spectrum (as
// long as in Feed) of every frame that completes. The ownership, ordering, in-place
// modification, InFill and allocation rules are those of Feed. It suits consumers
// that read the spectrum itself (for example its real part) and never the power.
// The feed methods share the framing state, so they may be mixed on one stream.
func (a *Analyzer) FeedSpectrum(src []float32, onFrame func(spec []complex64)) {
	for {
		var ok bool
		if src, ok = a.next(src); !ok {
			return
		}
		a.p.RFFT(a.spec, a.buf, a.window)
		onFrame(slices.Clip(a.spec))
		a.slide()
	}
}

// FeedPower is Feed for a consumer that reads only the power: it buffers and frames
// identically, and calls onFrame with the magnitude-squared power (as long as in
// Feed) of every frame that completes, without storing the complex spectrum. The
// ownership, ordering, InFill and allocation rules are those of Feed. It runs the
// kernel of Plan.PowerInto, which rounds differently from the power pass of Feed, so
// the two can differ in the last bit of a bin.
func (a *Analyzer) FeedPower(src []float32, onFrame func(power []float32)) {
	for {
		var ok bool
		if src, ok = a.next(src); !ok {
			return
		}
		// The buffer is a signal of exactly one frame, so this fills one row.
		a.p.STFTPower([][]float32{a.power}, a.buf, a.window, a.hop, f32.NoPad)
		onFrame(slices.Clip(a.power))
		a.slide()
	}
}

// next copies src into the analysis buffer. When that completes a frame it returns
// the unconsumed rest of src with ok true, and the caller transforms the buffer;
// otherwise it returns ok false and the buffer holds all of src. It is a method
// rather than a closure-taking helper so the caller's onFrame stays a direct,
// non-escaping call.
func (a *Analyzer) next(src []float32) (rest []float32, ok bool) {
	if len(src) == 0 {
		return src, false
	}
	took := copy(a.buf[a.fill:], src) // copies min(a.n-a.fill, len(src))
	a.fill += took
	if a.fill < a.n {
		return nil, false
	}
	return src[took:], true
}

// slide advances the analysis buffer by one hop after a frame was emitted.
func (a *Analyzer) slide() {
	copy(a.buf, a.buf[a.hop:])
	a.fill -= a.hop
}

// Inverse transforms a Hermitian half-spectrum spec back to at most FrameSize
// real time samples, writing into dst and returning the count. It is the inverse
// of the transform Feed runs (spec scaled by 1/FrameSize), so a consumer can
// modify the spec handed to onFrame and resynthesize the frame. Bins past
// len(spec) count as zero. Allocation-free; it reuses the plan scratch, so it must
// not run concurrently with Feed on the same Analyzer.
func (a *Analyzer) Inverse(dst []float32, spec []complex64) int {
	return a.p.IRFFT(dst, spec)
}

// Reset clears the analysis buffer so the next Feed starts a new stream. The
// configured window and the LimitBins limit are kept.
func (a *Analyzer) Reset() {
	clear(a.buf)
	a.fill = 0
}
