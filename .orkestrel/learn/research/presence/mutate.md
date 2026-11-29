### studies/qwen35/scenarios/presence-001.json
reason: change one byte of a sealed presence row, which the presence digests case must refuse
old:
```json
bicycle gear works
```
new:
```json
bicycle gear workz
```

### studies/presence/rubric.json
reason: change one byte of a sealed presence rule, which the presence digests case must refuse
old:
```json
unable to fail, and stops it.
```
new:
```json
unable to fail, and stops it!
```
