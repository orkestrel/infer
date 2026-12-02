# JPEG test fixtures: the script that fetched them

`fetch.ts` is the probe `s1-jpeg` ran on 2026-11-28 and 2026-11-29 to fetch learn's JPEG test fixtures
from public test suites (Go's image test data, image-rs's `jpeg-decoder` tests, and libjpeg-turbo's
test images), by the user's ruling: "Download a few public test images, I don't want another npm
package for something like that". It is copied unchanged from `tmp/probes/s1-jpeg/`, SHA-256
`e488effd44963f61ea85637080b7135fd15367c5a4f04738350554bcdcd0a0d9`. Its `--verify` mode rechecks every
fixture against `tests/fixtures/jpeg/manifest.json` without a network request.

The manifest records each kept file's source URL, licence, SHA-256, frame and scan headers, and its
pinned decoded digest. Two files the script fetches, `cmykFirst.jpg` and `cmykSecond.jpg`, came from
Mozilla's image tests by way of `jpeg-decoder`. Their own licence couldn't be confirmed, so the
Orchestrator dropped them from the fixtures on 2026-11-29. `cmyk.jpg` covers the CMYK branch alone,
and the YCCK branch and the CMYK branch without an Adobe segment are proved by one byte patched in
memory, since no public file holds them.
