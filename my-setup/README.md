# Meine LarpCity-Einstellungen

Fork von [larpcity/larp](https://git.larpcity.xyz/larpcity/larp), Stand **v1.4.0** (`ebb48959`), Lizenz GPL-3.0-or-later (siehe `LICENSE`).
Der Programmcode ist unverändert; ergänzt ist nur dieser Ordner. Spieldateien sind nicht enthalten.

Getestet auf: RTX 2060 12 GB, 16 GB RAM, Windows 11, Start als **Series S**.

## Einrichten

1. Offizielles v1.4.0-Paket von <https://git.larpcity.xyz/larpcity/larp/releases> entpacken.
2. `configure.cmd` ausführen und den eigenen Spielordner wählen.
3. Bei beendetem Spiel kopieren:

| Datei | Ziel im Ordner `Larp\` |
|---|---|
| `controls.ini` | `controls.ini` |
| `options.ini` | `options.ini` |
| `user.env` | `user.env` |
| `settings.ini` | `data\<Titel-ID>\settings.ini` (hier `7952987A`) |

4. `series-s.cmd` starten. Am grauen Startbildschirm **Enter** drücken.
