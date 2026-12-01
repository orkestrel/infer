# Backbone

How do `Backbone`, `BackbonePool`, and `Adapter` behave across cache warming, multi-slot `save`/`load` parking, adapter binding, scale changes, cache invalidation, pool member verification, and teardown?

## Reading

Every row below matches a live `(from, event)` observation when every populated condition cell matches the subject. Blank cells impose no check. Every matching active row (`state` is `holds`) concludes its outcome columns (`to`, `cache`, `result`), and overlapping active rows must agree on every outcome key.

## Axes

| column | part      | from                                                                               |
| ------ | --------- | ---------------------------------------------------------------------------------- |
| from   | condition | Backbone lifecycle state (`cold`, `warm`, `multi-slot`, `adapted`, `destroyed`)    |
| event  | condition | Operation issued against `Backbone` or `BackbonePool`                              |
| to     | outcome   | Resulting lifecycle state after the operation settles                              |
| cache  | outcome   | Observed cache effect (`populated`, `preserved`, `parked`, `cleared`, `unchanged`) |
| result | outcome   | Observed call result (`ok`, `binding`, `argument`, `destroyed`)                    |

## Transitions

| id          | from                                  | event                      | to         | cache     | result    | why                                                                                                                  | state | today |
| ----------- | ------------------------------------- | -------------------------- | ---------- | --------- | --------- | -------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| backbone-1  | cold                                  | predict                    | warm       | populated | ok        | First forward on an unadapted cold backbone warms the active cache slot                                              | holds |       |
| backbone-2  | warm                                  | predict                    | warm       | preserved | ok        | Continuing a warm unadapted backbone preserves its cached prefix                                                     | holds |       |
| backbone-3  | multi-slot                            | predict                    | multi-slot | preserved | ok        | Continuing an unadapted multi-slot backbone preserves its active and parked caches                                   | holds |       |
| backbone-4  | adapted                               | predict                    | adapted    | preserved | ok        | Forward on an adapted backbone preserves its adapted cache across steps                                              | holds |       |
| backbone-5  | cold \| warm \| multi-slot            | park                       | multi-slot | parked    | ok        | Switching conversation slots on an unadapted backbone saves and parks the prior slot                                 | holds |       |
| backbone-6  | adapted                               | park                       | adapted    | parked    | ok        | Switching conversation slots on an adapted backbone parks the adapted slot                                           | holds |       |
| backbone-7  | cold                                  | adapt-same \| adapt-clear  | cold       | preserved | ok        | Re-applying or clearing an absent adapter on a cold backbone preserves state                                         | holds |       |
| backbone-8  | warm                                  | adapt-same \| adapt-clear  | warm       | preserved | ok        | Re-applying or clearing an absent adapter on a warm backbone preserves its cache                                     | holds |       |
| backbone-9  | multi-slot                            | adapt-same \| adapt-clear  | multi-slot | preserved | ok        | Re-applying or clearing an absent adapter on a multi-slot backbone preserves parked slots                            | holds |       |
| backbone-10 | adapted                               | adapt-same                 | adapted    | preserved | ok        | Calling adapt with the same digest and scale preserves active and parked caches                                      | holds |       |
| backbone-11 | cold \| warm \| multi-slot \| adapted | adapt-new \| adapt-rescale | adapted    | cleared   | ok        | Changing adapter digest or scale clears active, delta, and parked caches                                             | holds |       |
| backbone-12 | adapted                               | adapt-clear                | cold       | cleared   | ok        | Clearing an active adapter returns to unadapted state and clears all caches                                          | holds |       |
| backbone-13 | cold                                  | adapt-bad-binding          | cold       | unchanged | binding   | Invalid adapter family, base digest, layer, mixer, or shape is refused with BINDING without altering a cold backbone | holds |       |
| backbone-14 | warm                                  | adapt-bad-binding          | warm       | unchanged | binding   | Invalid adapter binding is refused with BINDING without altering a warm cache                                        | holds |       |
| backbone-15 | multi-slot                            | adapt-bad-binding          | multi-slot | unchanged | binding   | Invalid adapter binding is refused with BINDING without altering parked slots                                        | holds |       |
| backbone-16 | adapted                               | adapt-bad-binding          | adapted    | unchanged | binding   | Invalid adapter binding is refused with BINDING without altering the active adapter                                  | holds |       |
| backbone-17 | cold                                  | adapt-bad-scale            | cold       | unchanged | argument  | Non-finite adapter scale is refused with ARGUMENT without altering a cold backbone                                   | holds |       |
| backbone-18 | warm                                  | adapt-bad-scale            | warm       | unchanged | argument  | Non-finite adapter scale is refused with ARGUMENT without altering a warm cache                                      | holds |       |
| backbone-19 | multi-slot                            | adapt-bad-scale            | multi-slot | unchanged | argument  | Non-finite adapter scale is refused with ARGUMENT without altering parked slots                                      | holds |       |
| backbone-20 | adapted                               | adapt-bad-scale            | adapted    | unchanged | argument  | Non-finite adapter scale is refused with ARGUMENT without altering the active adapter                                | holds |       |
| backbone-21 | cold                                  | pool-same                  | cold       | unchanged | ok        | Pooling a matching unadapted member admits the new backbone                                                          | holds |       |
| backbone-22 | warm                                  | pool-same                  | warm       | unchanged | ok        | Pooling a matching member beside a warm backbone admits the new backbone                                             | holds |       |
| backbone-23 | multi-slot                            | pool-same                  | multi-slot | unchanged | ok        | Pooling a matching member beside a multi-slot backbone admits the new backbone                                       | holds |       |
| backbone-24 | adapted                               | pool-same                  | adapted    | unchanged | ok        | Pooling a member with matching adapter digest and scale admits the new backbone                                      | holds |       |
| backbone-25 | cold                                  | pool-mismatch              | cold       | unchanged | binding   | Pooling a member with mismatched adapter binding refuses with BINDING and destroys the mismatch                      | holds |       |
| backbone-26 | warm                                  | pool-mismatch              | warm       | unchanged | binding   | Pooling a mismatched adapter member beside a warm backbone refuses with BINDING                                      | holds |       |
| backbone-27 | multi-slot                            | pool-mismatch              | multi-slot | unchanged | binding   | Pooling a mismatched adapter member beside a multi-slot backbone refuses with BINDING                                | holds |       |
| backbone-28 | adapted                               | pool-mismatch              | adapted    | unchanged | binding   | Pooling a member with a different adapter digest or scale refuses with BINDING                                       | holds |       |
| backbone-29 | cold \| warm \| multi-slot \| adapted | destroy                    | destroyed  | cleared   | ok        | Destroying a live backbone transitions to destroyed and releases its resources                                       | holds |       |
| backbone-30 | destroyed                             | destroy                    | destroyed  | unchanged | ok        | Destroying an already destroyed backbone is an idempotent no-op                                                      | holds |       |
| backbone-31 | destroyed                             | not destroy                | destroyed  | unchanged | destroyed | Any operation other than destroy on a destroyed backbone or pool rejects with DESTROYED                              | holds |       |
