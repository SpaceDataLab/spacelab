# Security policy

## Reporting a vulnerability

Report a suspected vulnerability privately, through GitHub's private vulnerability reporting: the
**Report a vulnerability** button on the repository's **Security** tab, or
<https://github.com/SpaceDataLab/spacelab/security/advisories/new>. Please do not open a public
issue or pull request for it.

A useful report names the crate and the version or commit, what the defect lets an input or a caller
do, and the smallest input that shows it. A memory-safety defect reached through the C ABI or the
Python bindings, a parser that panics or loops on a crafted file, and a dependency advisory that
reaches a shipped code path are all in scope. A wrong numerical answer is a defect too, but it is
not a secret: open an ordinary issue for it.

The report stays private while it is assessed and fixed. The fix is made on `main` and released in
the next version.
