# LarpCity turbo (experimental), based on v1.4.0

Unofficial experimental branch of [LarpCity](https://git.larpcity.xyz/larpcity/larp) (GPL-3.0-or-later). No game files included; you need your own copy.

## What is faster
Add to `Larp\user.env`, then let the shaders rebuild (almost every pipeline changes):

    LARP_TABLE_CBVS=1
    LARP_WIDE_VIEWS=1

* `LARP_TABLE_CBVS`: constants from tables are read as root constant buffers.
* `LARP_WIDE_VIEWS`: wide loads go through twin views with 16-byte elements.

## Measured
One PC (RTX 2060 12 GB, 16 GB RAM), one scene, two interleaved runs each:
**24.4 / 25.3 -> 27.9 / 27.6 FPS (about +10 %)**.

* Compared with our previous v1.4.0-based test build, **not** with an official release.
* The slowest frames (99th percentile, about 50 ms) did not improve.
* Measured on an earlier build of this branch, with the water replacement shaders excluded; not re-measured on this exact tree.
* Not compared with v1.4.3, which has its own speed-ups.
* Other scenes, rain, interiors and fast driving are untested. Water and character rendering showed faults in an earlier test build.

Build: `cargo build --release -p larp`

## Credits
LarpCity and its contributors; nine replacement shaders from AMER by Moriz Brasco (GPL-3.0); `LARP_LEGACY_MUL_ADD_ZERO` ported from PR 6699 by CaptainIgl00.
