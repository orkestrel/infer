# BrowserRouting

How do `chooseDevice` and `CachedSource` route execution between the browser page and a relay server, and handle IndexedDB cache misses, aborted partial stores, warm hits, piece corruption, and store clears?

## Reading

Every following row matches a live `(device, cache)` observation when every populated condition cell matches the subject. Blank cells impose no check. Every active row (`state` is `holds`) concludes its outcome columns (`route`, `refusal`, `upstream`, `result`), and overlapping active rows must agree on every outcome key.

## Axes

| column   | part      | from                                                                                                     |
| -------- | --------- | -------------------------------------------------------------------------------------------------------- |
| device   | condition | Device reading condition (`admitted`, `absent`, `fallback`, `buffer`, `binding`, `multiple`)             |
| cache    | condition | IndexedDB cache state (`cold`, `aborted`, `warm`, `corrupt`, `cleared`)                                  |
| route    | outcome   | Chosen execution route (`local`, `relay`)                                                                |
| refusal  | outcome   | Observed `chooseDevice` refusal summary (`clear`, `absent`, `fallback`, `buffer`, `binding`, `multiple`) |
| upstream | outcome   | Whether upstream bytes are read (`read`, `zero`)                                                         |
| result   | outcome   | Settled load result (`ok`, `source`)                                                                     |

## Routing

| id                | device   | cache   | route | refusal  | upstream | result | why                                                                                                         | state | today |
| ----------------- | -------- | ------- | ----- | -------- | -------- | ------ | ----------------------------------------------------------------------------------------------------------- | ----- | ----- |
| browserRouting-1  | absent   |         | relay | absent   | zero     | ok     | Missing WebGPU device reading refuses as absent alone and routes to relay with zero upstream reads          | holds |       |
| browserRouting-2  | fallback |         | relay | fallback | zero     | ok     | Fallback WebGPU adapter refuses as fallback and routes to relay with zero upstream reads                    | holds |       |
| browserRouting-3  | buffer   |         | relay | buffer   | zero     | ok     | Buffer requirement past maxBufferSize refuses as buffer and routes to relay with zero upstream reads        | holds |       |
| browserRouting-4  | binding  |         | relay | binding  | zero     | ok     | Binding requirement past maxStorageBufferBindingSize refuses as binding and routes to relay with zero reads | holds |       |
| browserRouting-5  | multiple |         | relay | multiple | zero     | ok     | Fallback adapter failing both size limits reports all three refusals in order and routes to relay           | holds |       |
| browserRouting-6  | admitted | cold    | local | clear    | read     | ok     | Admitted device on an empty cache reads pieces from upstream, publishes the entry, and returns exact bytes  | holds |       |
| browserRouting-7  | admitted | aborted | local | clear    | read     | ok     | Admitted device after an aborted partial store clears stale pieces and re-reads the file from upstream      | holds |       |
| browserRouting-8  | admitted | warm    | local | clear    | zero     | ok     | Admitted device on a complete IndexedDB entry serves verified bytes with zero upstream reads                | holds |       |
| browserRouting-9  | admitted | corrupt | local | clear    | zero     | source | Admitted device encountering a mutated stored piece refuses with SOURCE without reading upstream            | holds |       |
| browserRouting-10 | admitted | cleared | local | clear    | read     | ok     | Admitted device after clearing corrupt IndexedDB stores re-reads upstream and recovers exact bytes          | holds |       |
