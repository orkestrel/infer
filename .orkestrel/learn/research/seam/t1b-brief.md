# Word list brief

Read `input.json` beside this file. It is a JSON array of recipes, each with an `id`, a `name`, a `domain`, and a list of `fields`. Each field has a `field` name and an `entity` name.

A recipe works something out from numbers a person states in a message. A program finds each number by looking for the words next to it, and it already knows each field's own name.

For each field of each recipe, write two separate lists.

- `aliases`: up to 8 other words or short phrases a person would use for that field in a message, right next to its number. Write what people actually say. Keep each to one to three words. Do not repeat the field's own name.
- `units`: up to 4 words or short phrases that would come right after or right before the number when a person states this field. This is what the number counts or measures, as in `liters` or `beats a minute`, and it may not resemble the field's name at all. Keep each to one to three words.

Fewer is fine in either list, and never write more than the limit.

Write your result as one JSON object, with exactly this shape and nothing else in the file:

```json
{ "<recipe id>": { "<field name>": { "aliases": ["word"], "units": ["word"] } } }
```

Include every recipe and every field.

Do not read, list, or search any other file or folder, and run no commands. You only need this brief and `input.json`. This matters: what you write is a test, and it is only fair if you have not seen what it tests.
