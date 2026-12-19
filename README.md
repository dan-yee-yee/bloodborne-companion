# Bloodborne Mac companion

A companion for the Bloodborne Mac port: an in-game chat (typed or voice) that knows where you are,
follows quests and guides you. The chat model runs on your Mac.

Unofficial fan project, not affiliated with or endorsed by FromSoftware or Sony. No game is included.

**Back up your save first.** Some tools write to the running game (teleport, quest flags), and that
can end up in your save.

## You need

- Apple Silicon Mac, about 40 GB free disk
- Your own legally obtained, decrypted Bloodborne (CUSA03173) with the 1.09 update
- Xcode command line tools, Rosetta 2, Homebrew, Python 3.11 or newer

## Set up

```
git clone --recurse-submodules <this repo> bloodborne-companion
cd bloodborne-companion
export BB_GAME_DIR=/path/to/CUSA03173   # not needed if it is ~/Bloodborne/CUSA03173
./setup.sh
```

`setup.sh` tells you what is missing, then installs the Python packages, the memory helpers, the
screen reader and the models, and builds the port. `./setup.sh --dry-run` shows the steps first.

Then allow your terminal under System Settings > Privacy & Security > Screen Recording. The tools
capture only the game window, to read menus and prompts.

## Run

```
tools/launch_game.sh                                  # the game (--restart replaces a running one)
.venv/bin/python tools/bbapi/server.py                # game API, in a second terminal
.venv/bin/python models/cli.py chat qwen3-4b --chat-dir bloodborne_mac_port/out/macdata/chat   # third
```

In game, press F4 to chat, or hold T to talk. The launch script caps the game at 30 FPS
(`BB_FPS_LIMIT` changes that).

## The memory helpers

`setup.sh` installs `bb_read`, `bb_scan` and `bb_write` in `/usr/local/sbin` and lets your user run
them as administrator without a password. They refuse any process not named `bb-probe`.
Remove them with `tools/install_helpers.sh --uninstall`.

## Licence

The companion is MIT (see `LICENSE`). The port in `bloodborne_mac_port/` is a separate project under
the GPL (see its own licence files). Game data in `data/` was extracted from the game and belongs to
its owners; the MIT licence does not cover it.

## Credits

- [Bloodborne Mac port](https://github.com/Wooloomooloo2/bloodborne_mac_port), and the Linux and Windows ports before it
- [BBSC-Yharnam-Together](https://github.com/Amanises-Yharnam-Together/BBSC-Yharnam-Together) and [bb-tools](https://github.com/JamesCicada/bb-tools): game offsets and methods
