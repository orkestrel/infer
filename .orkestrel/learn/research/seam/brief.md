# Writing brief

You are writing short messages, the kind a person types to an assistant. Read `cases.json` beside this file. It is a JSON array, and each entry has an `id`, a `task`, a list of `facts`, and an `incidental` count.

For each entry, write one message from a person who `task`, in one to three sentences.

- State every fact in `facts`, with the exact amount given. Say the numbers however you would naturally write them.
- State nothing else about the task. In particular, invent no other fact about what is being worked out.
- `incidental` is how many other numbers to mention in passing that have nothing to do with the task, as people do: a date, a street number, how many kids they have, a year, an order number. When it is 0, mention none.
- Each message stands alone, and each is its own person. Vary how they write, as real people differ.
- Ask for the thing to be worked out, in your own words.

Write the result as JSON lines, one object per entry and in the same order, with exactly the two keys `id` and `text`. Write nothing else in that file.

Do not read, list, or search any other file or folder, and run no commands. You only need this brief and `cases.json`. This matters: what you write is a test, and it is only fair if you have not seen what it tests.
