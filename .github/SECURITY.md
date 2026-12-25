# Security

**Report a problem privately:** [open a private report](https://github.com/a-und-b/ComfyUI_AB_Wildcard/security/advisories/new) (Security → Report a vulnerability). Please don't use a public issue.

Helpful to know: the version, how ComfyUI was started (for example with `--listen`), and the steps to see the problem.

Fixes go into the newest version only, so please check that one first.

## What counts

AB Wildcard reads and writes wildcard files, reads images from allowed folders, and adds routes to ComfyUI's web server. A security problem is, for example, a workflow or request that

- reads or writes files outside the folders meant for it,
- runs code.

ComfyUI itself has no login. Anyone who can reach a ComfyUI started with `--listen` can use its nodes and read your wildcards, with or without this pack.
