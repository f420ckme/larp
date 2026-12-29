# My LarpCity setup

Fork of [larpcity/larp](https://git.larpcity.xyz/larpcity/larp) at **v1.4.0** (`ebb48959`), licensed GPL-3.0-or-later (see `LICENSE`).
The program code is unchanged. This folder (`my-setup/`) is the only addition. No game files are included.

Tested on: RTX 2060 12 GB, 16 GB RAM, Windows 11, started as **Series S**.

## Setup

1. Download the official v1.4.0 package from <https://git.larpcity.xyz/larpcity/larp/releases> and extract it.
2. Run `configure.cmd` and pick your own game folder.
3. With the game closed, copy:

| File | Destination in the `Larp\` folder |
|---|---|
| `controls.ini` | `controls.ini` |
| `options.ini` | `options.ini` |
| `user.env` | `user.env` |
| `settings.ini` | `data\<title-id>\settings.ini` (here `7952987A`) |

4. Start `series-s.cmd`. On the grey start screen, press **Enter**.
