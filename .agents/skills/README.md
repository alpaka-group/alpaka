# Alpaka agent skills

This directory contains two Agent Skills:

- `alpaka-usage` — public API usage for applications and agents writing alpaka
  code, with reference recipes and build/run notes inside the directory.
- `alpaka-development` — library development, build, test, portability, and
  contribution workflow. It requires the usage skill from the sibling
  `../alpaka-usage/SKILL.md`.

## In the alpaka repository

Clients that discover project-local Agent Skills under `.agents/skills/`
automatically see both skills when working in this checkout. Keep both
directories together so the development skill's sibling link works.

## In an application using installed alpaka

Copy or symlink the `alpaka-usage` directory into the consuming project's
`.agents/skills/` directory (or the project skill directory used by your agent
client) so the skill is available without relying on a home-directory install.
Keep the directory contents (`SKILL.md` and `references/`) together.

When working on alpaka library source in a separate checkout, copy or symlink
both `alpaka-usage` and `alpaka-development` together; the development skill
points to `../alpaka-usage/SKILL.md`.

If your agent client does not discover `.agents/skills/`, enable its project
skill support or point the client at the relevant `SKILL.md` through that
client's skill/instruction configuration.
