# Bloodborne Mac companion

A companion for the Bloodborne Mac port: an in-game chat (typed or voice) that knows where you are,
follows quests and guides you. The chat model runs on your Mac.

Unofficial fan project, not affiliated with or endorsed by FromSoftware or Sony. No game is included.

Early release: the setup script has not yet been run on a clean Mac.

**Back up your save first.** Some tools write to the running game (teleport, quest flags), and that
can end up in your save.

## You need

- Apple Silicon Mac, macOS 15 or newer, 16 GB of memory or more
- About 40 GB of free disk (about 30 GB of it is the game)
- Your own legally obtained, decrypted Bloodborne (`CUSA03173`) with the 1.09 update merged in
- An admin password (asked once)

The `CUSA03173` folder holds `eboot.bin`, `dvdroot_ps4/`, `sce_module/` and `sce_sys/`.

## Set up

```
git clone --recurse-submodules https://github.com/dan-yee-yee/bloodborne-companion.git
cd bloodborne-companion
./setup.sh
```

`setup.sh`:

1. Offers to install what is missing: Xcode command line tools, Rosetta 2, Homebrew, build tools
   and Python 3.11 or newer.
2. Asks where your game folder is (if it is not `~/Bloodborne/CUSA03173`) and checks it is 1.09.
3. Asks for Screen Recording permission. The tools capture only the game window, to read menus
   and prompts.
4. Installs the Python packages, the memory helpers, the screen reader and the models (about
   2.6 GB), then builds the port. The first build takes a long time.

`./setup.sh --dry-run` shows the steps without changing anything. It is safe to run again.

## Run

From the project folder, each in its own terminal:

```
tools/launch_game.sh                                  # the game (--restart replaces a running one)
.venv/bin/python tools/bbapi/server.py                # game API
.venv/bin/python models/cli.py chat qwen3-4b --chat-dir bloodborne_mac_port/out/macdata/chat   # chat
```

Pick **Continue** (or start a new game) on the title screen. In game, press **F4** to chat, or hold
**T** to talk. macOS asks for Microphone permission the first time; add `--no-voice` to the chat
command to turn voice off.

Try: "Where am I?", "What quest is next?", "Where is the Saw Spear?"

Settings: `BB_FPS_LIMIT` (frame cap, default 30), `BB_VOLUME` (0 to 1, default 1), `BB_GAME_DIR`
(game folder).

## Update

```
git pull
git submodule update --init --recursive
./setup.sh
```

## The memory helpers

`setup.sh` installs `bb_read`, `bb_scan` and `bb_write` in `/usr/local/sbin` and lets your user run
them as administrator without a password. They only accept a game process (`bb-probe`) that you
own. `bb_write` changes the running game.

```
tools/install_helpers.sh --status      # check them
tools/install_helpers.sh --uninstall   # remove them and the sudo rule
```

## Licence

The companion is MIT (see `LICENSE`). The port in `bloodborne_mac_port/` is a separate project under
the GPL (see its own licence files). Game data in `data/` was extracted from the game and belongs to
its owners; the MIT licence does not cover it.

## Credits

- [Bloodborne Mac port](https://github.com/Wooloomooloo2/bloodborne_mac_port), and the Linux and Windows ports before it
- [BBSC-Yharnam-Together](https://github.com/Amanises-Yharnam-Together/BBSC-Yharnam-Together) and [bb-tools](https://github.com/JamesCicada/bb-tools): game offsets and methods
