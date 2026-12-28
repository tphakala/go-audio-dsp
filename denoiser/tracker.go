package denoiser

import "math"

// MCRA constants (Cohen & Berdugo 2002), see the design spec section 5.3.
const (
	mcraAlphaS = 0.8  // power smoothing
	mcraDelta  = 5.0  // presence threshold on S / S_min
	mcraAlphaD = 0.95 // noise update smoothing
)

// mcraStartFrames is how many frames the start-up averages before the minimum
// search begins, at an overlap of up to mcraOverlap. One periodogram bin is a
// high-variance draw: about one in ten lies 10 dB or more below its mean. An estimate
// seeded from such a draw stays there: the minimum starts just as low, the smoothed
// power rises past mcraDelta times it, and the gate stays shut until the two-buffer
// minimum has rotated twice. The mean of (1+mcraAlphaS)/(1-mcraAlphaS) = 9
// independent frames has the variance of the smoothed power it hands over to; 3 more
// make up for the frames that straddle the end of a leading silence at the default
// 75% overlap. More would only take a longer piece of any signal present at the start
// for noise.
const mcraStartFrames = 12

// mcraOverlap is the FrameSize/HopSize ratio that mcraAlphaS, mcraAlphaD and
// mcraStartFrames are set for. All three work per frame, and at a higher overlap the
// same number of frames covers less audio. The smoothed power then averages nearly
// the same samples over and over and keeps a high variance, its window minimum sinks
// far below its mean, and the gate stays shut on plain noise, which leaves the
// estimate low for the whole stream (by 7 dB at overlap 16). Above this overlap
// newMCRA therefore stretches all three to span the same length of audio.
// mcraAlphaD has to follow mcraAlphaS: the two together set how much of an onset
// enters the estimate before the gate closes.
//
// Overlap 2 keeps the constants as they are. Its frames are nearly independent
// already, and smoothing over fewer of them raises the variance as well: the estimate
// would drop by 2 dB.
const mcraOverlap = 4

// mcra is a minima-controlled recursive-averaging noise tracker: per bin it
// smooths the frame power, tracks its minimum over a sliding window (the
// two-buffer trick), and updates the noise estimate only in frames where the
// smoothed power is within mcraDelta of that minimum (signal absent). The first
// startFrames frames that are not digital silence are averaged without a presence
// decision.
//
// The presence decision is hard (p = I, the paper's a_p is 0 here) rather
// than smoothed with a_p = 0.2: with the soft update, the first frame of a
// +30 dB onset leaks (1-0.8)*(1-a_d) = 1% of the onset power into the noise
// estimate, a +10 dB jump in that bin. Bird calls are exactly such onsets, so
// the gate closes immediately instead.
type mcra struct {
	s, smin, stmp []float32 // smoothed power, window minimum, running minimum
	noise         []float32 // the estimate the denoiser reads
	window, count int
	start         int // start-up frames averaged so far, up to startFrames

	// The constants for this stream's overlap, see mcraOverlap. The betas are
	// 1 - alpha rounded once; subtracting in float32 gives another value.
	startFrames   int
	alphaS, betaS float32
	alphaD, betaD float32
}

// newMCRA returns a tracker for frames of bins bins that searches its minimum over
// window frames; overlap is FrameSize/HopSize.
func newMCRA(bins, window, overlap int) *mcra {
	m := &mcra{
		s:      make([]float32, bins),
		smin:   make([]float32, bins),
		stmp:   make([]float32, bins),
		noise:  make([]float32, bins),
		window: max(window, 1),
	}
	overlap = max(overlap, mcraOverlap)
	// K frames cover K-1 hops and one frame, so it is the hops that scale.
	m.startFrames = (mcraStartFrames-1)*overlap/mcraOverlap + 1
	aS := math.Pow(mcraAlphaS, mcraOverlap/float64(overlap)) // exactly mcraAlphaS at mcraOverlap
	aD := math.Pow(mcraAlphaD, mcraOverlap/float64(overlap))
	m.alphaS, m.betaS = float32(aS), float32(1-aS)
	m.alphaD, m.betaD = float32(aD), float32(1-aD)
	m.reset()
	return m
}

// reset clears the tracker; the estimate reads epsPower until the first frame
// that is not digital silence (so frames before the tracker starts pass through
// unattenuated).
func (m *mcra) reset() {
	m.start = 0
	m.count = 0
	clear(m.s) // the start-up mean builds on it, and a non-finite bin keeps it
	for k := range m.noise {
		m.smin[k] = math.MaxFloat32 // unset until the start-up ends, see startUp
		m.stmp[k] = math.MaxFloat32
		m.noise[k] = epsPower
	}
}

// update feeds one frame's power spectrum.
func (m *mcra) update(power []float32) {
	if m.start < m.startFrames {
		m.startUp(power)
		return
	}
	for k, pw := range power {
		if !(pw < math.MaxFloat32) { // NaN or +Inf: skip the bin, keep the state finite
			continue
		}
		s := m.alphaS*m.s[k] + m.betaS*pw
		m.s[k] = s
		m.smin[k] = min(m.smin[k], s)
		m.stmp[k] = min(m.stmp[k], s)
		if s <= mcraDelta*m.smin[k] { // signal absent: recursive average
			m.noise[k] = max(m.alphaD*m.noise[k]+m.betaD*pw, epsPower)
		}
	}
	m.count++
	if m.count >= m.window {
		// Window boundary (Cohen's S_min = min(S_tmp, S); S_tmp = S): the
		// boundary frame seeds the new window as well as closing the old one.
		copy(m.smin, m.stmp)
		copy(m.stmp, m.s)
		m.count = 0
	}
}

// startUp feeds one of the first startFrames frames: the smoothed power and
// the noise estimate are the running mean so far. The minima stay unset, so the
// search begins with the first value smoothed from the settled mean and not at the
// lowest value on the way there.
//
// A frame of digital silence is skipped. It says nothing about the noise that
// follows, and a minimum of zero would shut the gate on every bin. The skip ends
// with the start-up: where a noise gate has cut the audio between calls to digital
// silence, skipping that silence for the whole stream would leave the tracker
// nothing but calls to learn from, and the denoiser would attenuate every one.
// Until the start-up ends, a call too short to fill it leaves the rest of it to the
// next call.
func (m *mcra) startUp(power []float32) {
	if silent(power) {
		return
	}
	m.start++
	w := 1 / float32(m.start)
	for k, pw := range power {
		if !(pw < math.MaxFloat32) { // NaN or +Inf: the bin keeps its mean
			continue
		}
		m.s[k] += (pw - m.s[k]) * w
		m.noise[k] = max(m.s[k], epsPower)
	}
}

// silent reports whether no bin of a frame holds finite power above epsPower, the
// floor of the noise estimate: digital silence, or a frame with nothing to measure.
// That is far stricter than silencePower, which also takes a very quiet recording
// for silence; noise at that level is still noise to start from.
func silent(power []float32) bool {
	for _, pw := range power {
		if pw > epsPower && pw < math.MaxFloat32 {
			return false
		}
	}
	return true
}
