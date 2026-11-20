if (!globalThis.crossOriginIsolated) {
	throw new Error(
		'The tester page is not cross-origin isolated: src:browser and app:browser must serve Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp.',
	)
}
