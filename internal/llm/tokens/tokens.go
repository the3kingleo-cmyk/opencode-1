// Package tokens provides a cheap, dependency-free token estimator.
//
// It is intentionally conservative (it over-counts a little): running out of
// context window is far worse than summarizing slightly early.
package tokens

// Estimate returns an approximate token count for s (about 3 bytes/token).
func Estimate(s string) int64 {
	if s == "" {
		return 0
	}
	return int64(len(s)+2) / 3
}

// ImageTokens is the flat estimate used for one attached image.
const ImageTokens = 1000

// PerMessageOverhead covers role markers and message framing.
const PerMessageOverhead = 6
