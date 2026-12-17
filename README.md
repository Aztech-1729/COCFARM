# COCFARM

> [!NOTE]
> **Not affiliated with, endorsed by, or connected to Supercell.** Clash of Clans is a trademark of Supercell Oy.

<img src="farmbot/assets/cocfarm.png" alt="COCFARM logo" width="96" align="right">

**A Clash of Clans farming bot for Windows (`Aztech-1729/COCFARM`).** It plays the game for you on an
Android emulator (BlueStacks, LDPlayer or MuMu Player): it attacks, collects your loot and
looks after your village, in **both the home village and the builder base**.

[![windows-exe](https://github.com/Aztech-1729/COCFARM/actions/workflows/windows-exe.yml/badge.svg)](https://github.com/Aztech-1729/COCFARM/actions/workflows/windows-exe.yml)

**[⬇ Download the latest release](https://github.com/Aztech-1729/COCFARM/releases/latest)** · [All releases](https://github.com/Aztech-1729/COCFARM/releases)

> [!WARNING]
> **Using this bot can get your Clash of Clans account banned.** Botting breaks
> Supercell's Terms of Service, and Supercell bans accounts it catches,
> temporarily or for good. Only use it on an account you're willing to lose.

![The COCFARM Dashboard](readme/dashboard.png)

## What it does

**Farming**
- ⚔️ **Farms the home village.** It finds bases with the loot you want, deploys your army and looks for spell targets, fires the heroes' abilities, and comes home. It can activate your **super troops** before a battle, paying with dark elixir.
- 🎯 **Deploys right at the red line.** Troops land just outside the red line, or just outside the buildings where it can't be seen, not out at the map's edge.
- 🏰 **Fits your Town Hall.** The loot a base must have follows suggested amounts for your Town Hall, rising as it goes up (see them all in a table, or type your own). What you haven't unlocked yet is greyed out, and your village (from the game's Data Export) is a click away.
- 📦 **Knows when to stop.** A battle ends early once your storages are full, and the loot cart is left alone while they are.
- 🛠️ **Farms the builder base.** It plays both stages of builder battles with your hero and troops (an all **Night Witch** army works best), fires the hero's ability when it's charged, and uses the **Clock Tower**'s free boost.
- 🔄 **Switches between villages for you.** With **Auto switch** on, it farms one village until its storages are full, then moves to the other.
- 🏰 **Raids the Clan Capital (beta).** On Raid Weekends it uses every raid attack with the capital army you set in the game. Super Miners get Healing spells just ahead of where they're digging, and Lightning goes on the defences in their way.

**Looking after your village**
- 💰 **Collects everything.** Resources, the loot cart, and in the builder base the gem mine and the elixir cart.
- 🧱 **Spends your spare loot (if you turn it on).** It upgrades as many walls as the spare covers, all at once. When a storage is full it starts the dearest upgrades it can pay for: buildings and heroes in the order you pick, research and pets. It also **upgrades the Town Hall**, **builds new buildings** as they unlock, and clears gravestones. This works in both villages and never uses gems.
- 🤝 **Helps your clan.** It fills donation requests with troops and spells suited to each requester's Clan Castle level, and requests troops for you.

**Running it**
- 👥 **Farms several accounts at once (beta).** Switch on a farm for each emulator instance (LDPlayer, MuMu or BlueStacks, mixed as you like), all from one page. Each account keeps its own settings, picked by the player name in the game, and one account is never farmed twice. Farms sharing a port are moved off it by themselves.
- ⏰ **Plays when you want.** You pick the hours, a daily attack range and random breaks, so it plays more like a person.
- 🛟 **Recovers by itself.** If the game gets stuck it restarts it, and if the emulator stops answering it restarts that too. A farm that stops anyway **starts again by itself** after a wait, maintenance breaks are waited out, and an extra (builder base, Clan Capital, upgrades) that keeps failing is paused instead of stopping the farm. A game that isn't in English is named rather than reported as stuck.
- 📱 **Sets up the emulator the same way every time.** Screen size, CPU, memory, frame rate and phone model are set by itself, ads over the game are switched off, and the emulator is muted (with a switch to turn it off).
- 🧑 **Plays like a person.** Switch on habits one by one (taps around a button, varied pauses and swipes, a battle rhythm of its own) and see in a table how much time each adds.
- 📊 **Tracks your loot.** The History page shows every attack and what you gained.
- 🔔 **Sends Telegram & Windows alerts.** You'll hear when storage is full, when it stops (with a summary of the run), and get a daily summary.
- ⬆️ **Updates itself** from GitHub releases, in one click, and shows what's new afterwards. It also adds itself to the Start menu, and to Installed apps so you can uninstall it.

## Get started

1. **Install an emulator** ([BlueStacks 5](https://www.bluestacks.com/),
   [LDPlayer 9 or 14](https://www.ldplayer.net/), or [MuMu Player](https://www.mumuplayer.com/))
   and sign in to Clash of Clans in it. **Set the game to English** (Settings → Language): COCFARM
   finds its buttons by their English words. Windows itself can be in any language.
2. **Download COCFARM.** Get `COCFARM-windows.zip` from the
   [latest release](https://github.com/Aztech-1729/COCFARM/releases/latest) and unzip it anywhere.
3. **Open `COCFARM.exe`.** If Windows warns you, click **More info → Run anyway**.
4. **Follow the short tour.** The first time, COCFARM walks you through picking your emulator,
   checking it can see the game, and choosing what to farm. It sets the emulator up by itself.
   (Updating never shows the tour again; the emulator settings are under **Advanced → Emulator**.)
5. **Press Start** (or F5). That's it.

**Updating:** COCFARM tells you when a new version is out. Press **Update now**, then
**Restart and update** once it's downloaded. Your settings, history and pictures are kept.
You can also check by hand under **Advanced → App → Updates**.

### Tested emulators

Home village and builder base attacks were tested live on each of these (COCFARM 0.6.0):

| Emulator | Version | Android |
|---|---|---|
| BlueStacks 5 | 5.22.110.1028 (Pie 64-bit) | 9 |
| LDPlayer 9 | 9.5.25.0 | 9 |
| LDPlayer 14 | 14.0.29.2 | 14 |
| MuMu Player | 6.8.9.0 (COCFARM 0.9.0) | 15 |

Other versions will likely work too. If yours doesn't, please
[report it](https://github.com/Aztech-1729/COCFARM/issues/new/choose) with the emulator and its version.
BlueStacks, LDPlayer and MuMu Player can all run side by side.
COCFARM sets the emulator's screen (860 × 672), CPU cores, memory, frame rate and phone model (a OnePlus 10 Pro) by itself,
and mutes it; you can turn that off under **Advanced**.

### Several accounts at once (beta)

Each farm plays one emulator instance and keeps to the account signed in there. Farms can mix
emulators: LDPlayer, MuMu Player and BlueStacks side by side. All of them run from the **Farms** page, which
opens from the account at the bottom left of the side bar:

1. **Farms** lists every emulator instance on this PC. Switch one on and it becomes a farm. To make another
   instance, press **New instance** and pick an emulator. On LDPlayer and MuMu, it copies the last farm's
   instance, game included. On BlueStacks, COCFARM opens the **Multi-Instance Manager**: clone an instance
   there, and COCFARM adds the farm once it appears. The bin on an instance's row deletes it from the
   emulator, after asking (an emulator's first instance is never deleted). Instances of other emulators show
   under **Other emulator instances**, ready to switch on.
2. The copy is signed in to the same account. Open it once and switch to another account with Supercell ID.
   It stays on that account from then on.
3. Pick the farms to run with their switches, then press **Start**. **Stop** switches them all off, each after
   its current step. While farms run, a switch starts or stops its own farm too. A farm finds its account's
   profile by the player name it sees.

**View** shows a farm in the main window. Every farm keeps farming while another one is shown. The small
square button opens a farm in a window of its own; closing that window switches the farm off. Each instance
needs about 2 CPU cores and 4 GB of memory.

## A quick look

| Farms | Home village: loot to look for |
|---|---|
| ![Farms page](readme/farms.png) | ![Home village settings](readme/home_village.png) |
| Every emulator instance on this PC, one switch each. | Loot minimums for your Town Hall, with a table of every Town Hall's suggested amounts. |

| Home village: attacking | Home village: upgrades |
|---|---|
| ![Attack settings](readme/attacking.png) | ![Upgrade settings](readme/upgrades.png) |
| Troops, spells, heroes and super troops. | Walls, buildings, heroes, research and the Town Hall. |

| Raid Weekend | Builder base |
|---|---|
| ![Raid Weekend settings](readme/raid_weekend.png) | ![Builder base settings](readme/builder_base.png) |
| Clan Capital raids, with heals and Lightning for Super Miners. | How builder battles are played. |

| History | When to play |
|---|---|
| ![History page](readme/history.png) | ![When to play page](readme/when_to_play.png) |
| Every attack, daily totals, and a chart you can hover for exact numbers. | Playing hours, breaks, and when to stop. |

| Like a person | Alerts |
|---|---|
| ![Like a person page](readme/like_a_person.png) | ![Alerts settings](readme/alerts.png) |
| Human habits, and the time each one adds. | Telegram and Windows alerts for full storages, stops and a daily summary. |

![Setup page](readme/setup.png)

## Tips

- **Spending loot is off by default:** turn on walls and upgrades under
  **Home village → Village** (and **Builder base → Village**), and set how much to keep.
- **Super troops:** switch on **Activate super troops** under **Home village → Attacking**.
  It pays 25,000 dark elixir for each, and never uses a Super Potion or gems.
- **Builder base army:** train only Night Witches.
- **Spells** — In Auto mode with card pictures and `smart_spells`, `tactical_ai` and
  `tactical_spells` enabled, home village battles outside league bonus farming can finish
  with spells left. When health bars disappear, the tracker looks for sustained motion
  between the deployment points and the core. This estimates where fighting is happening
  and can mistake effects for troops. Rage favors the main group and Haste favors movement.
  Heal looks for repeated damage or prolonged fighting near multiple defenses. Poison
  needs nearby hostile bars. Freeze and Ice Block require a fresh defense scan. Without a working local defense
  model those two spells stay in the bar. The first scan requests the model in the
  background and verifies both files before use. Set `smart_spells = false` in the attack
  section to use the previous casting behavior.
- **Spell diagnostics** — Set the environment variable `COCFARM_SPELL_OVERLAY` to a
  writable, dedicated JPEG path before launch. The bot replaces that file with the latest
  annotated battle view. Arrows show movement, circles show proposed and recent effects,
  and the text shows frame age and the decision. Leave it unset to save no overlays.
- **Check what the bot sees:** scout a base in the game, then press
  **What the bot sees** under **Advanced**.
- **Keyboard shortcuts:** F5 starts, Esc pauses, and Ctrl+1 to Ctrl+8 switch pages.

### Removing Home village obstacles

Start with **Remove obstacles** off under **Home village → Village → Collecting**.
The current detector needs English game titles and the standard 860 × 672
emulator view that COCFARM normalizes to 1177 × 920.

1. With the bot stopped, zoom out on the Home map. In **Advanced → Pictures**,
   select the map entry for an ordinary obstacle, press **Take screenshot**,
   draw a tight crop around the object, enter a variant name, and press **Save picture**.
   Add a variant for each appearance you want the bot to recognize.
2. Select an ordinary obstacle in the game without pressing Remove. Save its
   full selected title in the matching title entry. Also save the shared
   **Remove button**, **Gold removal cost icon**, and **Elixir removal cost icon**
   from their selected panels. Use just the button or icon in each crop.
3. Expand **Remove obstacles**, choose the types you want, and turn it on.
   A type with missing pictures is skipped. The bot removes at most one per
   Home round, keeping the configured matchmaking gold and wall elixir reserves.
   The detector is designed for ordinary obstacles. Seasonal decorations can
   look similar and are outside the supported set.

Obstacle pictures go in `templates/obstacles/`. Templates in that folder can
be tracked in Git and are included in Windows builds when present. Use
**Advanced → Pictures** to add any missing pictures.

### The Craft Event

While the Crafting Station is in the village (the event, each December), the
bot opens its Orders board every few hours. Once a material shows it's full
(the red "!" by its count), it crafts every free order the materials allow in
that one visit. It never taps Refresh (gems), Trade, the Craft Pass or the
paid order. Turn it off with **Craft Event orders** (Home village).

## Something went wrong?

The Dashboard tells you what happened in plain words, with a button to fix it.
If the game gets stuck, COCFARM restarts it by itself, and restarts the emulator if needed
(up to three times). After three failed rounds in a row, it stops, says why, and starts
again by itself after a wait (unless you pressed Stop or it isn't signed in).
For more detail, check `logs/farmbot.log` and the screenshots in `screens/errors/` (`instances/<farm>/screens/errors/` for farms after the first)
in the COCFARM folder.

## Community

Questions, ideas and results go in [**Discussions**](https://github.com/Aztech-1729/COCFARM/discussions):

| Category | For |
|---|---|
| 📣 [Announcements](https://github.com/Aztech-1729/COCFARM/discussions/categories/announcements) | New releases and news |
| 🙏 [Q&A](https://github.com/Aztech-1729/COCFARM/discussions/categories/q-a) | Questions about using COCFARM |
| 🔌 [Setup and emulators](https://github.com/Aztech-1729/COCFARM/discussions/categories/setup-and-emulators) | Installing, connecting, the Setup page |
| ⚔️ [Home village](https://github.com/Aztech-1729/COCFARM/discussions/categories/home-village) | Searching, attacking, collecting, walls, donations |
| 🛠️ [Builder base](https://github.com/Aztech-1729/COCFARM/discussions/categories/builder-base) | Builder battles, the hero, the elixir cart |
| 💡 [Ideas](https://github.com/Aztech-1729/COCFARM/discussions/categories/ideas) | Feature requests (upvote the ones you want) |
| 🙌 [Show and tell](https://github.com/Aztech-1729/COCFARM/discussions/categories/show-and-tell) | Your loot, settings and army |
| 💬 [General](https://github.com/Aztech-1729/COCFARM/discussions/categories/general) | Anything else |

Found a bug? [Open an issue](https://github.com/Aztech-1729/COCFARM/issues/new/choose); the form asks for what's needed to fix it.

<details>
<summary><b>For developers</b></summary>

COCFARM is written in Python. It controls the emulator over ADB, reads the
screen with OpenCV, and has a [PySide6](https://doc.qt.io/qtforpython-6/) +
[Fluent Widgets](https://github.com/zhiyiYo/PyQt-Fluent-Widgets) window.
Every setting is listed in [`farmbot.example.toml`](farmbot.example.toml).
See [the private V5.2 setup and replay guide](scripts/VISION_52.md) for GPU configuration and benchmarks.

```sh
# For Windows DirectML use .[vision-dml,stream] in a clean environment.
pip install -e ".[vision,stream]"
farmbot gui         # the window
farmbot run         # farm without the window
farmbot devices     # list emulator instances and their ADB ports
farmbot inspect     # show the loot, troop cards and deploy points it sees
farmbot pictures    # list the button pictures and which are missing
```

**Releases:** every push and pull request makes the
[`windows-exe`](.github/workflows/windows-exe.yml) workflow build
`COCFARM.exe` with PyInstaller and self-test it. Pushing a version tag like
`v1.2.3` also publishes it as a GitHub release under that version.

**License & attribution:** Modified and maintained in `Aztech-1729/COCFARM` (V5.2 Precision R8 & Combat AI V2).
COCFARM is free software under the [GNU GPL v3 or later](LICENSE).
The libraries it bundles (Qt, Fluent Widgets, OpenCV and others) are listed with
their licenses in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

</details>
