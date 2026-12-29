# ProseMask

Answers what `ProseMask` allows, masks, refuses at end-of-sequence, and transitions to across all 5 states (`owed`, `open`, `brace`, `tick1`, `tick2`) and every token class.

## Reading

Every row matches a `ProseMask` transition subject when all populated condition cells match. Blank cells impose no check. Every active row (`state` is `holds`) concludes `to`, `tokenBlocked`, and `endStatus`, and overlapping active rows must agree on every outcome key.

## Axes

| column       | part      | from                                                                                                                                                             |
| ------------ | --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| from         | condition | Current `ProseMask` state (`owed`, `open`, `brace`, `tick1`, `tick2`)                                                                                            |
| tokenClass   | condition | Classified decoded token piece (`end`, `ws`, `plain`, `delimOwed`, `braceOpen`, `helloBrace`, `jsonStart`, `fence`, `quote`, `spaceQuote`, `tick`, `doubleTick`) |
| to           | outcome   | Next `ProseMask` state returned by `advance` (`owed`, `open`, `brace`, `tick1`, `tick2`)                                                                         |
| tokenBlocked | outcome   | Whether `mask` sets `logits[token]` to `-Infinity` (`blocked`, `allowed`)                                                                                        |
| endStatus    | outcome   | Whether `mask` leaves end-of-sequence `END` unmasked (`refused`, `allowed`)                                                                                      |

## Rules

| id           | from  | tokenClass                                             | to    | tokenBlocked | endStatus | why                                                                                        | state | today |
| ------------ | ----- | ------------------------------------------------------ | ----- | ------------ | --------- | ------------------------------------------------------------------------------------------ | ----- | ----- |
| proseMask-1  | owed  | ws                                                     | owed  | allowed      | refused   | In owed state, ws keeps owed with END refused.                                             | holds |       |
| proseMask-2  | owed  | end                                                    | open  | blocked      | refused   | In owed state, end tokenClass is blocked with END refused.                                 | holds |       |
| proseMask-3  | owed  | delimOwed \| jsonStart \| fence \| tick \| doubleTick  | owed  | blocked      | refused   | In owed state, leading delimiter tokenClass stays owed and blocked with END refused.       | holds |       |
| proseMask-4  | owed  | braceOpen                                              | owed  | blocked      | refused   | In owed state, braceOpen tokenClass stays owed and blocked with END refused.               | holds |       |
| proseMask-5  | owed  | plain \| quote \| spaceQuote                           | open  | allowed      | refused   | In owed state, plain, quote, or spaceQuote tokenClass opens prose with END refused.        | holds |       |
| proseMask-6  | owed  | helloBrace                                             | brace | allowed      | refused   | In owed state, helloBrace tokenClass moves to brace with END refused.                      | holds |       |
| proseMask-7  | open  | jsonStart                                              | open  | blocked      | allowed   | In open state, jsonStart tokenClass is blocked and stays open with END allowed.            | holds |       |
| proseMask-8  | open  | fence                                                  | tick2 | blocked      | allowed   | In open state, fence tokenClass is blocked and advances to tick2 with END allowed.         | holds |       |
| proseMask-9  | open  | end \| ws \| plain \| delimOwed \| quote \| spaceQuote | open  | allowed      | allowed   | In open state, safe tokenClass stays open with END allowed.                                | holds |       |
| proseMask-10 | open  | braceOpen \| helloBrace                                | brace | allowed      | allowed   | In open state, braceOpen or helloBrace tokenClass enters brace with END allowed.           | holds |       |
| proseMask-11 | open  | tick                                                   | tick1 | allowed      | allowed   | In open state, tick tokenClass enters tick1 with END allowed.                              | holds |       |
| proseMask-12 | open  | doubleTick                                             | tick2 | allowed      | allowed   | In open state, doubleTick tokenClass enters tick2 with END allowed.                        | holds |       |
| proseMask-13 | brace | ws                                                     | brace | allowed      | allowed   | In brace state, ws keeps brace with END allowed.                                           | holds |       |
| proseMask-14 | brace | end \| plain \| delimOwed                              | open  | allowed      | allowed   | In brace state, end, plain, or delimOwed tokenClass returns open with END allowed.         | holds |       |
| proseMask-15 | brace | jsonStart \| quote \| spaceQuote                       | open  | blocked      | allowed   | In brace state, jsonStart, quote, or spaceQuote tokenClass is blocked with END allowed.    | holds |       |
| proseMask-16 | brace | fence                                                  | tick2 | blocked      | allowed   | In brace state, fence tokenClass is blocked and advances to tick2 with END allowed.        | holds |       |
| proseMask-17 | brace | braceOpen \| helloBrace                                | brace | allowed      | allowed   | In brace state, braceOpen or helloBrace tokenClass stays brace with END allowed.           | holds |       |
| proseMask-18 | brace | tick                                                   | tick1 | allowed      | allowed   | In brace state, tick tokenClass enters tick1 with END allowed.                             | holds |       |
| proseMask-19 | brace | doubleTick                                             | tick2 | allowed      | allowed   | In brace state, doubleTick tokenClass enters tick2 with END allowed.                       | holds |       |
| proseMask-20 | tick1 | jsonStart                                              | open  | blocked      | allowed   | In tick1 state, jsonStart tokenClass is blocked and returns open with END allowed.         | holds |       |
| proseMask-21 | tick1 | fence                                                  | tick2 | blocked      | allowed   | In tick1 state, fence tokenClass is blocked and advances to tick2 with END allowed.        | holds |       |
| proseMask-22 | tick1 | end \| ws \| plain \| delimOwed \| quote \| spaceQuote | open  | allowed      | allowed   | In tick1 state, non-tick safe tokenClass clears to open with END allowed.                  | holds |       |
| proseMask-23 | tick1 | braceOpen \| helloBrace                                | brace | allowed      | allowed   | In tick1 state, braceOpen or helloBrace tokenClass enters brace with END allowed.          | holds |       |
| proseMask-24 | tick1 | tick                                                   | tick2 | allowed      | allowed   | In tick1 state, tick tokenClass advances to tick2 with END allowed.                        | holds |       |
| proseMask-25 | tick1 | doubleTick                                             | tick2 | blocked      | allowed   | In tick1 state, doubleTick tokenClass is blocked to prevent triple ticks with END allowed. | holds |       |
| proseMask-26 | tick2 | jsonStart                                              | open  | blocked      | allowed   | In tick2 state, jsonStart tokenClass is blocked and returns open with END allowed.         | holds |       |
| proseMask-27 | tick2 | fence                                                  | tick2 | blocked      | allowed   | In tick2 state, fence tokenClass is blocked and stays tick2 with END allowed.              | holds |       |
| proseMask-28 | tick2 | end \| ws \| plain \| delimOwed \| quote \| spaceQuote | open  | allowed      | allowed   | In tick2 state, non-tick safe tokenClass clears to open with END allowed.                  | holds |       |
| proseMask-29 | tick2 | braceOpen \| helloBrace                                | brace | allowed      | allowed   | In tick2 state, braceOpen or helloBrace tokenClass enters brace with END allowed.          | holds |       |
| proseMask-30 | tick2 | tick                                                   | tick1 | blocked      | allowed   | In tick2 state, tick tokenClass is blocked to prevent triple ticks with END allowed.       | holds |       |
| proseMask-31 | tick2 | doubleTick                                             | tick2 | blocked      | allowed   | In tick2 state, doubleTick tokenClass is blocked to prevent triple ticks with END allowed. | holds |       |
