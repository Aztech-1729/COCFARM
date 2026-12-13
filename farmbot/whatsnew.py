"""What's new in each version, in a player's words: shown once after an
update, so a returning player learns what changed without reading the
release page.

The version last shown is kept in ``update.json`` (it survives updates).
"""

from __future__ import annotations

from pathlib import Path

from farmbot import __version__
from farmbot.update import STATE, _load, _save, parse_version

# Newest first. Each change is (kind, headline, detail): the kind is one of
# KINDS, the headline says what the player gets in a few words, and the
# detail (may be empty) explains it in one plain sentence, not how it's done.
KINDS = ["New", "Improved", "Fixed"]

NOTES: dict[str, list[tuple[str, str, str]]] = {
    "1.14.0": [
        ("New", "See your builders at work",
         "A Builders card on the Dashboard (and on the phone page) lists what each village's builders and "
         "laboratories are upgrading and the time left."),
        ("New", "An alert when an upgrade starts",
         "Alerts → When an upgrade starts: what COCFARM started and when it'll be done, on Discord, Telegram "
         "or your desktop."),
        ("New", "Work toward B.O.B",
         "Builder base → Upgrades: the builder base's upgrades go first to what B.O.B, your 6th builder, still "
         "needs (a defense to 9, a troop to 18, heroes to 45 levels). On by default; Gear Ups are yours to do."),
        ("New", "Pick who Revive Spells bring back",
         "Home village → Attacking → Heroes: choose one hero or several (say, only the Duke), and a Revive Spell "
         "brings them back each time they fall, by their card on the bar. None picked: whichever hero falls."),
        ("New", "Builder Base obstacles removed",
         "Builder base → Village → Remove obstacles (off by default): once a day, paid with gold and elixir above "
         "the walls' reserves, never gems. The home village's run is now once a day too."),
        ("Improved", "Another account plays while builders are busy",
         "With account switching on, an account whose builders are all busy hands over to another account on the "
         "same emulator instead of pausing, and the bot goes back to it once an upgrade is done."),
        ("Improved", "Revive Spells kept for the heroes",
         "A Revive Spell in the army is kept for a fallen hero whatever spells you have cast, and a hero greyed by "
         "their ability isn't taken for fallen."),
        ("Fixed", "Abilities used every time",
         "A hero ability with several uses (the King's Blizzard Axe) gets all of them."),
        ("Fixed", "B.O.B counted too soon",
         "B.O.B is counted as a builder only once unlocked, not as soon as B.O.B Control is built."),
        ("Fixed", "The 100% reward is picked",
         "The final \"Pick a Reward!\" popup, under the Victory ribbon, is read and its card taken."),
        ("Fixed", "\"End when storages are full\" stays off",
         "Turning it off is kept; so is turning off the Clock Tower's free boost."),
    ],
    "1.13.0": [
        ("New", "See what changes before it does",
         "Pasting a share code, loading a saved setup or copying another account's settings first shows each "
         "setting that would change, from what it is to what it becomes; nothing changes until you press Apply."),
        ("New", "Undo a copy or paste",
         "History on the Share codes card (Home village → Attacking) keeps your settings from before each copy, "
         "paste or setup load for 7 days; Restore puts back only what that one changed."),
        ("New", "Choose your event rewards",
         "Home village → Attacking → Ending the battle: for each \"Pick a Reward!\" popup in a battle (the first, "
         "the second and the final one at 100%), take the left, middle or right card, or the one the game "
         "recommends with its thumbs-up; a troop picked is placed and a spell cast straight away."),
        ("Improved", "Reward popups taken sooner",
         "A popup is picked within about 2 seconds of showing, a greyed-out \"Full!\" card is never tapped, and the "
         "battle isn't ended for \"no loot\" while a reward's troops are still going in."),
        ("Improved", "Account names with emoji read",
         "When switching accounts, names with emoji in them are read, and each Supercell ID is remembered with "
         "the account it loads."),
        ("Improved", "Obstacles found on more sceneries",
         "Trees, Bushes, Mushrooms and Gem Boxes are found under haze and behind the village's buttons too."),
        ("Fixed", "Play Store offers closed",
         "An offer the Play Store opens over the game (a Play Pass trial) is closed and the game brought back, "
         "instead of the bot tapping on it."),
    ],
    "1.12.2": [
        ("New", "Switch accounts when full",
         "Once an account's storages are full, the bot signs the game in to the next account in Settings → "
         "Switch ID and farms that one, until every account is full. One switch for every farm, at the top of the "
         "Farms page."),
        ("Improved", "The Farms page lists each farm's accounts",
         "Farms come first, each with the accounts it plays under it and whether its emulator can switch "
         "between them (read once per run, and kept: Read again after adding an account to the game); "
         "accounts no farm plays are listed after them."),
        ("New", "Change any account's settings",
         "Click the account at the bottom of the side bar and pick another one to change its settings, "
         "without starting the farm."),
        ("New", "Share codes",
         "Copy your attack settings, or all of them, as one line of text to paste in Discord; whoever copies it "
         "loads it with Paste code (Home village → Attacking). Your emulator, alerts and storages never go in one."),
        ("New", "Your saved army recipe",
         "Name one of the game's saved recipes (Battle, Edit Army, Saved Recipes) on the Army tab, and the bot "
         "makes it your army."),
        ("New", "Removing Home obstacles",
         "Gem Boxes, Stones, Trees, Bushes, Trunks and Mushrooms are removed for you, on any scenery."),
        ("New", "The window in 15 more languages",
         "Arabic, Bengali, Czech, Greek, Persian, Finnish, Filipino, Hindi, Hungarian, Malay, Dutch, Romanian, "
         "Swedish, Thai and Traditional Chinese."),
        ("Improved", "Spells: Auto or Bat Spells only",
         "Auto casts every spell in the bar, each its own way (Earthquakes on the walls, Rage with the troops, a "
         "Heal when a hero is hurt). Settings and setups still on \"Bats + quakes\" or \"All spells\" are Auto now."),
        ("Improved", "Told when Google Play wants a game update",
         "The log says to update Clash of Clans in Google Play on that emulator, instead of that the game closed."),
        ("Fixed", "No loop over a Star Bonus Snack",
         "When the game asks again before a Magic Snack is used, its Use is pressed, instead of swiping on under "
         "the question."),
        ("Fixed", "BlueStacks farm limit kept",
         "A fourth BlueStacks player no longer opens while three is the limit, and Stop ends a farm whose player "
         "can't be confirmed closed."),
        ("Fixed", "Earthquakes first with a big army",
         "When the troop bar scrolls, the Earthquakes on its last screen now open the walls where the army goes "
         "in, before any troop goes down, instead of landing on random spots after them."),
        ("Fixed", "Back from \"Anyone there?\" at once",
         "When the game was left idle and shows \"Reload Game\" over a chest or a battle's result, it's "
         "pressed first, instead of tapping what's under it for minutes until the game restarts."),
        ("Fixed", "No endless wait on a chest after a battle",
         "A chest that won't open on the way home is left after a few tries, and the next round carries on."),
        ("Improved", "Fewer swipes along the troop bar",
         "With a big army the bar goes back to its start without an extra swipe, and a later spell's card is "
         "looked for on the side it was seen."),
        ("Fixed", "Every Heal of a card is cast",
         "With a big army, after one Heal the game keeps its card picked and the bot lost sight of it: the "
         "rest of the card's Heals now go too."),
    ],
    "1.12.1": [
        ("Fixed", "The language you pick sticks",
         "With account profiles, a language picked in Advanced → App or the tour went back after Restart. "
         "It's now kept for COCFARM as a whole, whichever account is on."),
        ("Improved", "Opening without the pause",
         "The loading card grows into the window and fades without stopping halfway."),
        ("Fixed", "Connection lost as a battle ends",
         "Try Again is tapped and the battle is finished, instead of the round failing."),
        ("Fixed", "The Battle button after a reload",
         "The Welcome Back popup that comes after Reload is closed, so searching can start."),
    ],
    "1.12.0": [
        ("New", "COCFARM in your language",
         "The window comes in 15 languages. A new install starts in the language Windows uses; change it in "
         "Advanced → App → Language and press Restart."),
        ("New", "Pick your language in the welcome tour",
         "The tour's first step lists every language, and the tour goes on in the one you pick."),
        ("Improved", "Shorter setting descriptions",
         "Troops go, Attack setups, upgrades and other settings explain themselves in fewer words."),
        ("Fixed", "Troops no longer press the boost buttons",
         "Troops dropped near End Battle could tap Boost Heroes instead, and the heroes were never placed."),
        ("Fixed", "Spells spread round the base when one side shows",
         "When the red line only shows on one side of the screen, Totem Spells go round the whole base instead "
         "of bunching up."),
        ("Fixed", "Heroes from Town Hall 4",
         "The Barbarian King comes at Town Hall 4 with the Hero Hall, so hero settings are no longer locked "
         "until Town Hall 7."),
    ],
    "1.11.0": [
        ("Improved", "Heroes go in with the troops",
         "Heroes and siege machines join the troops on the side most of them went in, so more of the loot is "
         "taken."),
        ("New", "Totem Spells are cast",
         "A Totem Spell in your army goes down round the base right after the first troops, instead of being "
         "left in the bar."),
        ("New", "The Grand Warden walks or flies with the army",
         "He is set to fly with an air army and to walk with a ground one, by himself."),
        ("Fixed", "Misread loot no longer ends a battle",
         "A loot reading bigger than any base can hold is thrown out instead of ending the battle early."),
        ("Fixed", "The Star Bonus chest is opened",
         "After claiming the Star Bonus, its chest is waited for and opened."),
        ("Improved", "Earthquakes aren't wasted",
         "No spot gets more Earthquake Spells than it takes to break its wall."),
    ],
    "1.10.0": [
        ("New", "AI help on your own PC",
         "With Ollama installed, an AI on this PC (no cloud, no key) explains the errors in your log, changes "
         "settings from a sentence (you approve each change first) and suggests a next step between rounds."),
        ("New", "Dashboard in your browser",
         "See how your farms are doing in a browser, on this PC only or on your network with a token. It only "
         "shows, it changes nothing."),
        ("New", "Troops and spells by their role",
         "Each card in your army is played for what it does, from its picture: tanks first, then the damage, "
         "with healers and spells where they help."),
        ("New", "Saved attack setups", "Save how you attack and switch between setups and strategies."),
        ("New", "Town Hall plans and upgrade advice",
         "Plans for your Town Hall level, advice on what to upgrade next, and a score for each base."),
        ("New", "More ways to be told",
         "Alerts through Telegram or Windows notifications, and a message when an upgrade is done."),
        ("New", "Stop targets and a donations-only mode",
         "Stop once you reach a target, or only donate. Minimums go down by themselves when searching drags on, "
         "and your settings are backed up."),
        ("Fixed", "No troops dropped on the screen's edge",
         "Points next to the edge of the screen are skipped, so no troops go to the very top."),
        ("Fixed", "Private details kept out of logs",
         "Your webhook, Telegram bot token and chat id no longer show in logs you share."),
    ],
    "1.9.9": [
        ("New", "The COCFARM Discord server",
         "A click away at the bottom of the side bar, and in the README."),
        ("New", "Limit on farms open at once",
         "Choose how many emulator farms run at the same time, counting BlueStacks, LDPlayer and MuMu together. "
         "Farms past the limit wait their turn. Off by default."),
        ("New", "Clan Castle troops without a siege machine",
         "Your Clan Castle reinforcements are deployed even when the army has no siege machine."),
        ("Fixed", "Builder battles without a hero",
         "The counted troops go down, and the battle stops if a troop count can't be read."),
        ("Fixed", "No white strip while resizing", "The window keeps its own colour while you resize it."),
    ],
    "1.9.8": [
        ("New", "Clan Games (beta)",
         "Off by default. Picks the challenge with the quickest points it can do (stars, loot, buildings, Builder "
         "Base or a unit in your army), plays it in normal rounds and picks the rewards. Play up to 4,000 or "
         "10,000, and trade in challenges it can't do or that are stuck."),
        ("New", "Emulator display checked at connect",
         "An unusual screen size or density is reset and the game restarted, so the bot sees what it expects."),
        ("Fixed", "Upgrade Confirm at other zoom sizes", ""),
        ("Fixed", "Emulator settings that don't stick",
         "MuMu, LDPlayer and BlueStacks settings are read back, tried again once, then warned about."),
    ],
    "1.9.7": [
        ("New", "Town Hall 19",
         "Its new buildings, troops, spells, pets and Clan Castle level."),
        ("New", "Empty the Clan Castle before a request",
         "Off by default: the castle is emptied and troops requested in one trip, without opening clan chat."),
        ("Improved", "Why a request didn't go out",
         "The log says whether the request button was free or on cooldown."),
    ],
    "1.9.6": [
        ("Improved", "Quicker, steadier Builder Base rounds",
         "Upgrades, walls and battles go on from the second base without trips back, the attack cooldown is "
         "waited out, and a search that runs too long is cancelled."),
        ("New", "Full Elixir Cart collected",
         "Collected at once, and left while the elixir storage is full."),
        ("Fixed", "Builder Base walls at the list's end", "Thanks to Leviaria."),
        ("Fixed", "Build list taps and swipes",
         "A row half under the list's title is brought into view first, and the village isn't dragged when the "
         "list closes."),
        ("Fixed", "A boat home that didn't sail", "It's tapped again."),
        ("Fixed", "Zooming out on a zoomed-in village",
         "A pinch the game ignored was taken as zoomed out, so the village could stay zoomed in."),
        ("Improved", "Donations",
         "Greyed-out cards aren't lost, a request that names its units gets them first, and siege machines and "
         "main troops further along the list are reached."),
        ("Improved", "Royal Champion walk",
         "Her Invisibility Spells lead the way and follow her better."),
    ],
    "1.9.5": [
        ("New", "League bonus farming",
         "Turn it on under Attacking → Ending the battle: every base is attacked, the whole army goes down at once "
         "round the base (troops on every side, spells such as Totems spread round it before the heroes), and the "
         "battle is left as soon as the Overall Damage reaches 70% (or what you set), where the league bonus is paid "
         "in full. Most battles take well under a minute."),
        ("Fixed", "Barch squads",
         "The Barch squad's green card is now seen in the troop bar, so armies built on it are deployed."),
        ("Fixed", "Every Earthquake goes down",
         "Earthquakes went down so fast on one spot that the game sometimes took only 2 or 3 of the 4. They're now "
         "a moment apart, and the card's count is checked after each spot: any that didn't go down are cast there "
         "again."),
        ("Improved", "Earthquakes not piled up",
         "Earthquakes left over after 4 on each spot get a spot of their own when there are 2 or more (11: 4, 4 "
         "and 3), instead of all going on the last spot."),
        ("Improved", "Heroes ahead of the army behind Earthquakes",
         "With Earthquakes on the way in, the heroes and siege machine now go down first and clear the outside "
         "there; the troops follow a few seconds later and go on in through the open walls."),
        ("Improved", "4x sooner",
         "The 1x button is pressed once the whole army is down (troops, spells, heroes and siege), whenever it "
         "shows: straight away during events that show it from the battle's start, in the last minute otherwise."),
        ("Fixed", "A zoom-out that slides the view",
         "When the emulator stops passing two-finger zooms (LDPlayer, when its ctrl+scroll zoom stops too), zooming "
         "out slid the view over, and in a battle the game then took no taps at all. The view is now put back and "
         "the game is sent to the background and back (about 10 seconds), which brings zooming back; in a battle "
         "this happens before anything is deployed, on the same base. The game is reopened only if that fails."),
        ("Fixed", "The village left off to one side after a battle",
         "Since the game's latest update, the village no longer comes back centred after a battle, so collecting, "
         "upgrades and the next battles went to one side. Before any village job, the village is now dragged back "
         "to where the game showed it when it loaded. The village is only zoomed out and centred when a job needs "
         "it (collecting, the loot cart, gravestones, the builder base), so most rounds go straight to the next "
         "battle."),
        ("Improved", "Spells closer to the base's middle",
         "In league bonus farming, spells such as Totems now go round the base a little in from its edge, among "
         "the buildings, instead of out where the troops are dropped."),
        ("Fixed", "Clan chat opened while collecting",
         "A resource bubble right next to the clan chat button could open the chat instead. Bubbles beside the "
         "screen's buttons are now skipped."),
    ],
    "1.9.3": [
        ("Fixed", "Troops round bases on busy sceneries",
         "On sceneries busy right round the map (sweets, a temple, city blocks, factories, a harbour) and on "
         "jungles thick with decorations, troops now go round the base itself instead of to the screen's corners."),
        ("Fixed", "An Attack! tap that doesn't take",
         "When the army window after Find a Match stays up after Attack!, COCFARM taps it again instead of "
         "waiting and restarting the game."),
        ("Fixed", "The New Content window",
         "When the game updates while running, its New Content window is refreshed and the search starts again, "
         "instead of waiting on it and restarting the game."),
        ("Improved", "Keep attacking with full storages",
         "\"End battle when storages are full\" is now first under Attacking → Ending the battle and says how "
         "to turn it off; the log says so too when it ends a battle."),
        ("New", "Pause when there's nothing left to upgrade",
         "When every builder is busy and nothing can be started, COCFARM closes the game and waits until the "
         "first upgrade is done, then carries on. It works without the Windows wake-up too."),
        ("New", "Hero equipment upgrades",
         "Equipment can go in the upgrade order: pick the pieces in the order you want them, or leave it to the "
         "Blacksmith's list. Pieces you're short of ore for, or that need a higher Blacksmith, are skipped."),
        ("Fixed", "Random and spread spells go where they say",
         "Random spells land on a new spot inside the base each battle, and spread spells go evenly round its "
         "centre instead of in a line on one side."),
        ("New", "Queen and Champion walks",
         "Pick a hero walk under heroes: the Archer Queen (her Healers behind her) or the Royal Champion goes in "
         "alone first and walks round the base, clearing what she can; the army follows her in from her side once "
         "she falls. Once she's hurt, Invisibility Spells keep her hidden one after another, each where she is "
         "(by the bar over her head). "
         "A Champion with the Spirit Fox hides by herself."),
        ("New", "Earthquake Spells",
         "Pick \"Bats + quakes\" under spells: Earthquakes go first, four at a time (or as many as you set) on "
         "the walls where the army goes in, the outer walls then the core's, and the army goes in behind them "
         "from that side. Good with Valkyries. \"Earthquakes go: Middle\" casts them after the troops instead. "
         "\"Funnel first\" (off unless you pick it): two troops (or the heroes, all but the Warden) clear each side of the way in "
         "first, so the army walks straight in."),
        ("Fixed", "Troops on city, stone and snow sceneries",
         "Where there's no grass, golden walls were taken for the red line and troops refused. The base is now "
         "found by its buildings, whatever colour the ground is."),
        ("Fixed", "Troops on the skull jungle",
         "The forest's shade hid the red line along the top of the skull jungle, so troops went to fixed lines "
         "there. The line is now used where the ground along it is plain."),
        ("Fixed", "Donating to a request others fill",
         "When other clan members fill a request while COCFARM is donating, the game turns its next donation "
         "down. COCFARM now sees that and moves on to the next request, instead of tapping on and crashing the game."),
        ("Fixed", "Siege machine donations",
         "The donate window is scrolled now, so the troops further along and the siege machines at the end of "
         "the row are found. The siege you picked is donated."),
        ("Improved", "Faster donations, every request",
         "Shorter gaps between donations, and every request in the chat is filled before it closes, those that "
         "come in meanwhile too."),
        ("Fixed", "Clan Castle requests on time",
         "The timer on the Request button is read right now (\"59s\" and \"3m\" were misread), a request that's "
         "nearly free is waited for in the chat, and donations failing no longer hold requests up."),
    ],
    "1.9.2": [
        ("New", "Snacks and potions are used for you",
         "Turn on \"Use snacks and potions\" and, when the box left of Build shows a number, COCFARM uses every "
         "item marked Use. Ones already working and greyed-out \"Full!\" ones are left alone."),
        ("Fixed", "Boosted loot is read right",
         "With a loot snack on, the loot shows in yellow and doubled: COCFARM reads it and judges each base on "
         "its loot divided by the boost, so your minimums still mean what they say."),
        ("Improved", "Settings carried over on the loading screen",
         "After a new download, the question about bringing your farms over is asked on COCFARM's loading "
         "screen instead of a separate window."),
    ],
    "1.9.1": [
        ("Fixed", "COCFARM opens again",
         "1.9.0's window didn't open: a part of Qt it needs was left out of the download."),
        ("New", "The game is updated for you",
         "When Clash of Clans asks for a new version, COCFARM presses Update, updates it in the Play Store, "
         "waits for the first load and carries on. The Play Store in the emulator must be signed in."),
    ],
    "1.9.0": [
        ("Fixed", "Works with the November game update",
         "The bigger Continue button under a chest's reward, the new Request button in clan chat, the "
         "lighter storage box and the restyled chest room are all recognised again."),
        ("New", "The daily Star Bonus",
         "Home battles are fought for stars until the day's five Star Bonus stars are earned, then the "
         "bonus is claimed and its chest opened. Switch it off under Home village → Attacking."),
        ("New", "Screens from future updates got past",
         "When a screen stays unknown, COCFARM reads its buttons' words and taps one that only goes on or "
         "closes (Skip, Continue, Close), never one that buys or quits."),
        ("New", "Collect the Clan Castle treasury",
         "Switch it on under the village's collecting: the castle is found by its \"Request\" or \"Full!\" "
         "label, at most every 6 hours, and only what fits your storages is taken."),
        ("New", "Ice and loot bubbles",
         "Loot bubbles over buildings are told by their colour, so collecting works on any village, and the "
         "ice cube is collected too (its own Ice switch)."),
        ("New", "Put the helpers to work",
         "An idle Builder's Apprentice or Lab Assistant is put on the upgrade or research with the most time "
         "left."),
        ("New", "Close COCFARM between upgrades",
         "When every builder and the laboratory are busy, COCFARM can close the game and itself, and Windows "
         "opens it again when the first upgrade is done."),
        ("Improved", "Choose what gets upgraded",
         "Pick only certain buildings or research, and start spending a resource at an amount you set instead "
         "of only when its storages are full. Build list names are read, green ones included."),
        ("New", "Troops toward the loot",
         "A new placement drops the army by the base's elixir storages and collectors instead of all around."),
        ("New", "Clan Capital raid report",
         "After raids, Discord gets each district's % before and after, and the log has a result line for "
         "every raid. New settings let you try other district orders and spell timings."),
        ("New", "\"Emulator open\" on the Farms page",
         "A pill shows which farms' emulator instances are open on this PC, and on their account."),
        ("New", "Farms carried over to a new folder",
         "A COCFARM unzipped into a new folder offers to copy your farms, accounts and pictures from the old "
         "one."),
        ("Fixed", "The builder base's storages",
         "Closing the storage box no longer taps the boat under it and sails home."),
        ("Improved", "A refreshed window",
         "New icons and a tidier layout across the pages."),
    ],
    "1.5.4": [
        ("New", "Clan war and ranked battles (beta)",
         "COCFARM can make your war attacks on battle day and the day's ranked battles. These are fought for "
         "stars: the army goes in together from one side (or a corner), and the spells follow it."),
        ("New", "A bug report in two clicks",
         "Advanced → Bug report → Copy for a bug report copies your emulator, the game's version, your "
         "settings, the errors of the last days and the log, with player names, tags, instance names, your "
         "Windows user name and the folders above COCFARM's taken out. Paste it into the GitHub bug form."),
        ("New", "Screenshots that are safe to share",
         "The Bug report tab shows what the game looked like when a round failed. Player and clan names, clan "
         "chat and a war map's names are blocked out; drag a box over anything else before you copy it."),
        ("Improved", "Logs that tell what went wrong",
         "When a round fails, the log now says where, what the bot was doing and what it saw. Crashes are "
         "kept too, and the log no longer stops when two COCFARM windows are open past midnight."),
        ("New", "A short tour for a new install",
         "The first time, COCFARM walks you through picking your emulator, checking the game and choosing "
         "what to farm. Updating never shows it again."),
        ("Improved", "Looks around between battles",
         "Like a player does: a look at the clan chat, the Build list or the village now and then."),
        ("Fixed", "Zooming out keeps working",
         "If fast taps fail on an emulator, the pinch to zoom out still works."),
    ],
    "1.5.3": [
        ("Improved", "Super Miners are healed where they dig",
         "In Raid Weekend, Healing spells go just ahead of the Super Miners, by where they're heading, every 17 "
         "seconds from 25 seconds in (sooner if one gets low). The view follows them when they dig off screen, "
         "and Lightning waits for them, then hits the buildings in their way."),
        ("New", "Suggested loot amounts for every Town Hall",
         "The loot a base must have now follows new amounts for your Town Hall and rises with it. Switch "
         "'Suggested amounts' off to keep your own, and press 'See all' for a table of every Town Hall."),
        ("Improved", "Every emulator is the same phone",
         "BlueStacks, MuMu Player and LDPlayer are all set up as a OnePlus 10 Pro."),
        ("Fixed", "MuMu Player is muted",
         "MuMu Player's Android 15 kept its sound on; it's now muted like the other emulators."),
        ("New", "Other emulator instances on the Farms page",
         "Instances that aren't farms yet are listed in their own group, ready to switch on."),
        ("Fixed", "Update now shows the download",
         "Pressing Update now opens the Updates box, scrolled down to it, and the update bar no longer shows "
         "an error once it's closed."),
    ],
    "1.5.2": [
        ("New", "A stopped farm starts again by itself",
         "When a farm stops on a problem, it waits 10 minutes (then 20, then 40), restarts the emulator and "
         "carries on, with the time shown on its card and sent to Discord. Press Pause or Stop to cancel. A "
         "farm that isn't logged in, shares its account with another farm, or needs you (a missing emulator, "
         "or one COCFARM mustn't open) stays stopped."),
        ("Improved", "Maintenance breaks are waited out",
         "Instead of stopping, the farm closes the game and looks again every 5 minutes until Supercell's break "
         "is over, then carries on."),
        ("Improved", "Extras never stop a farm",
         "If collecting, the clan, Clan Capital raids, upgrades or (in Auto) the builder base keep failing, "
         "that one is left alone for 2 hours and the farm goes on attacking."),
        ("Fixed", "The Town Hall is upgraded",
         "With 'Upgrade the Town Hall' on, it's now upgraded first among the buildings, right after new "
         "ones. It's under none of the list's Defense, Resource or Army types, so it was only looked at "
         "last, or never with heroes off, after everything else had taken the builders and the gold."),
        ("Fixed", "Fewer taps on Build for free walls",
         "Each free wall closes the list, so it's opened again for the next one. It no longer taps the tab "
         "twice each time: the bot now sees which tab is open (it's lighter) and taps one only when it isn't. "
         "Only 5 walls are put down a round, so a village with many "
         "waiting no longer spends minutes on them between attacks. The rest come in later rounds."),
        ("New", "Leave when the storages are full",
         "A battle ends once the loot taken fills your storages (the ones picked under When these storages are "
         "full, or all of them): the rest of it couldn't be kept. Switch it off under Home village → Attacking → "
         "Ending the battle."),
        ("Improved", "Quicker upgrade rounds",
         "The build list's filter menu is waited on by what shows (open, a button lit, closed) instead of set "
         "pauses. A filter already set isn't set again in the same round, and one that's empty (no hero "
         "upgrades yet, say) isn't opened again for an hour. A round at Town Hall 4 went from 61 s to 35-47 s."),
        ("Improved", "A short build list isn't scrolled",
         "When the whole list is on show (the empty background under its last row), the bot no longer swipes "
         "it looking for more."),
        ("Improved", "No loot cart while the storages are full",
         "The loot cart keeps its loot until it's collected, so it's left for later while every storage is "
         "full, and collectors of a full storage are left too."),
        ("Fixed", "No dark elixir before Town Hall 7",
         "A dark elixir storage size copied over from another farm's settings no longer counts on an account "
         "that can't have dark elixir yet, and research never looks for dark elixir upgrades there."),
        ("Fixed", "No boat search at Town Hall 4",
         "The builder base's boat can only be repaired from Town Hall 5, so a Town Hall 4 no longer drags the "
         "view around looking for it."),
        ("Fixed", "Storages measured again before they're spent",
         "A storage size read before new storages were built made gold look full early, so it was spent every "
         "round before it could reach a big upgrade like the Town Hall. A storage that looks full is now "
         "measured again first (at most once an hour)."),
        ("Fixed", "Windows in French and other languages",
         "Connecting to LDPlayer no longer fails with a 'charmap' codec error on a Windows that isn't in "
         "English: Windows' own commands are read in its console's language, and an emulator's port is "
         "found whatever language Windows is in."),
        ("New", "A game that isn't in English is named",
         "COCFARM reads the game's English buttons. When it recognises nothing and the emulator is in another "
         "language, it now says the game should be set to English, instead of only 'stuck'."),
        ("Fixed", "A Windows user name with accents",
         "COCFARM in a folder like C:\\Users\\Jérôme couldn't load its pictures of the game's buttons, save "
         "screenshots or read the player's name. Pictures now load and save at any path."),
        ("Fixed", "Stuck in the Clan Capital",
         "A game left on the Capital's raid map is taken home instead of being restarted over and over."),
        ("Fixed", "MuMu Player's slow first start",
         "When Android is up but the emulator never answers, the start is given up on after 75 seconds, not 2 "
         "minutes, and tried again. A slow first boot still gets its full time."),
        ("Improved", "Every emulator side by side, no copies",
         "LDPlayer 9, LDPlayer 14, MuMu Player and BlueStacks can farm at the same time. An instance whose "
         "connection port is another farm's isn't offered as a farm, new instances get a port of their own, and "
         "BlueStacks is given a free port before it starts, so no instance has to be copied to get out of the way."),
        ("New", "Delete the old instance after a move",
         "When a farm was copied to a new instance, the notice has a button to delete the old one and free its "
         "disk space."),
        ("New", "Two COCFARM windows don't fight",
         "A farm's emulator instance and its account are kept for it across every COCFARM open on the PC: a "
         "second COCFARM won't start a farm on them, or close an emulator the other is farming with."),
        ("Fixed", "MuMu Player starts after LDPlayer",
         "LDPlayer's background service could stay behind and hang MuMu Player's start. If no LDPlayer instance "
         "is running, COCFARM ends it and starts MuMu Player again."),
        ("Improved", "Disk space checked before a MuMu copy",
         "A new MuMu Player instance isn't started on a drive without room for it, and a failed LDPlayer copy "
         "leaves no empty instances behind."),
        ("Improved", "Builders from 0 and simpler Upgrades",
         "The builders slider starts at 0, and upgrades your Town Hall can't do yet are greyed out, with "
         "settings that can't apply hidden."),
    ],
    "1.5.1": [
        ("New", "Farms move off a shared port by themselves",
         "LDPlayer gives instance N the port 5555 + 2N in every version, so LDPlayer 9 and 14 (and MuMu Player's "
         "first instance, which listens on 5555 too) can want the same one. Instead of stopping, the farm that "
         "started later copies its instance to one with a port of its own (the game and its login go with it) "
         "and plays that from then on. The old instance is kept."),
        ("New", "One account, one farm",
         "Two farms on the same account log each other out. Each farm reads the player's name once its game is "
         "open; if another farm already plays that account, this one closes its game and stops, and says so."),
        ("New", "Stop any farm from the Farms page",
         "Each farm that's playing has its own Stop button: no need to show it in the window first. A second "
         "press stops it straight away."),
        ("New", "Mute switch and builder limits",
         "Advanced → Emulator → Keep the emulator muted (on by default). Upgrades → how many builders may be busy "
         "at once, for the "
         "home village and the builder base; the log says how many are working, free and kept free."),
        ("Improved", "Fewer trips to the Build menu",
         "New buildings are looked for in one list across gold and elixir, a busy Laboratory is seen from its "
         "count without opening its tab, and a building that won't upgrade is passed over for an hour instead of "
         "tapped every round."),
        ("Fixed", "A new Laboratory or Town Hall is seen the same day",
         "The village data was read once a day, so research could stay \"locked\" for hours after the Laboratory "
         "went up. It's read again after the bot builds something new, and every two hours while things are "
         "still locked."),
        ("Improved", "The window opens faster",
         "Pages are built the first time they're shown, with the logo breathing while they load."),
        ("Fixed", "Muting on LDPlayer 14",
         "Android 9's volume command differs from newer Androids': the emulator is muted on both now."),
        ("Improved", "Every emulator is set up the same",
         "LDPlayer, MuMu Player and BlueStacks always get the screen COCFARM is trained on (860 × 672, 240 DPI), "
         "2 CPU cores, 4 GB of memory and 60 FPS, and LDPlayer and MuMu the same phone model. Anything changed in "
         "the emulator is put back when the bot connects, so these are no longer in Settings."),
        ("Fixed", "No more emulator ads over the game",
         "MuMu Player's and LDPlayer's own store apps showed other games' ads over Clash of Clans, and a tap on "
         "one opened the Play Store. COCFARM switches those store apps off when it connects; any ad that still "
         "shows is closed with its X."),
        ("New", "New buildings are built",
         "Buildings your Town Hall has unlocked but you haven't built yet come before upgrades, put down where "
         "the game places them (move them whenever you like). New walls, which are free, are put down too. "
         "Switch it off in Upgrades → Build new buildings."),
        ("Improved", "The Town Hall is upgraded too",
         "When the game says the Town Hall can't be upgraded yet (other buildings first), the bot closes that "
         "and starts the next upgrade, instead of spending nothing. Switch it off in Upgrades → Upgrade the "
         "Town Hall to keep it for yourself."),
        ("Fixed", "An upgrade that won't start no longer stops others",
         "If a building's upgrade doesn't open (locked, say), the bot moves on to the next one instead of giving "
         "up on that resource for the round."),
        ("Fixed", "\"Unable to attack\" is waited out",
         "When the game won't start a battle (one left early still runs), the bot spots the white \"Unable to "
         "attack\" screen even where its words look a little different, presses Return Home, closes the game for "
         "3 to 5 minutes and searches again."),
        ("Fixed", "Ranked Battle is never started",
         "While a battle left midway still runs, the battle menu shows a countdown where Find a Match goes, and "
         "the bot could tap Ranked Battle's Find a Match instead. It now only ever taps the regular one, and "
         "takes the countdown as the sign to wait."),
        ("Fixed", "Attacks below Town Hall 7",
         "A low Town Hall's Find a Match button (with its cost under it) wasn't recognised, so the bot never "
         "started a battle there."),
        ("Fixed", "A game that closes mid-battle is noticed at once",
         "Before, the bot watched an empty screen until the battle's 3 minutes were up and then blamed a missing "
         "result screen; now it restarts the game within seconds."),
        ("Improved", "Searching copes with slow emulators",
         "The bot waits longer for a base to show, measures the screen's size again if Next can't be found, taps "
         "Next again when the same base comes back, and after a battle waits for the result screen (taking any "
         "reward on it) before going home. When something does go wrong, the log says exactly what."),
    ],
    "1.5.0": [
        ("Improved", "Troops go right up to the red line",
         "Troops land just outside the red line (half as far out as before), and where it can't be seen, just "
         "outside the buildings instead of out at the map's edge. Works on any window size; older settings move "
         "up to the line on their own."),
        ("New", "Play like a person",
         "A new page of habits you switch on one by one: taps that land around a button, varied pauses and "
         "swipes, a different battle rhythm each time, a look at each base, and more. It shows how much time "
         "each habit adds."),
        ("New", "Settings that fit your Town Hall",
         "The loot to look for starts at amounts that suit your Town Hall and goes up with it, until you type "
         "your own. Anything your Town Hall hasn't unlocked yet, like dark elixir, spells, heroes or the builder "
         "base, is greyed out with a note saying why."),
        ("New", "Your village data",
         "Once a day the bot reads your village from the game's own Data Export. The Village tab's Show button "
         "lists your Town Hall, buildings and army."),
        ("Improved", "Profiles named after your account",
         "A new profile takes the player name shown in the game instead of staying \"Account 1\"."),
        ("Fixed", "\"Unable to attack Village\" is waited out",
         "After a battle that didn't finish, the game refuses new ones for a while: the bot closes the game for "
         "a few minutes and carries on, instead of failing round after round."),
        ("Improved", "Says why MuMu won't start",
         "When MuMu Player hangs while starting and LDPlayer's background service is still running (it stops "
         "MuMu starting), the message says so and how to end it."),
        ("Improved", "Smoother window","Resizing the COCFARM window no longer stutters."),
    ],
    "1.0.0": [
        ("New", "Farm several accounts at once (beta)",
         "Switch on a farm for each emulator instance on the Farms page (LDPlayer, MuMu Player or BlueStacks, "
         "mixed as you like) and start them all together. Each farm keeps to the account signed in there."),
        ("New", "Make and delete emulator instances",
         "New instance copies one on LDPlayer or MuMu Player, and the bin on a row deletes one, after asking."),
        ("New", "Each farm in the main window or its own",
         "View shows a farm in the main window while the others keep farming; the small button opens it in a "
         "window of its own."),
        ("New", "Stops on Clash of Clans' maintenance break",
         "When the game is down for maintenance, the bot stops and says why instead of retrying."),
        ("Fixed", "Google Play's \"Rate Clash of Clans\" box is closed",
         "It could sit over the game after a battle and stop the bot; COCFARM now answers Never."),
        ("Fixed", "Buttons found on every farm",
         "A farm added from the Farms page could look for buttons at the wrong size and stop with \"find-a-match "
         "button did not appear\"."),
        ("Fixed", "MuMu Player stays connected",
         "A dropped MuMu Player connection no longer loops on \"Lost the connection; reconnecting\"."),
        ("Fixed", "LDPlayer 14 starts with LDPlayer 9 installed",
         "COCFARM no longer mistakes LDPlayer 14 for LDPlayer 9 and stops with \"LDPlayer 9 did not close\"."),
        ("Improved", "Faster tabs and start-up",
         "Switching to the Farms page and opening COCFARM with several farms no longer lag."),
        ("Improved", "Clearer wall messages",
         "When a wall costs more than you have, the log says so instead of \"couldn't read the price\"."),
    ],
    "0.9.9": [
        ("Fixed", "LDPlayer connects every time",
         "LDPlayer's own background helper could take the connection away, so the bot stopped with \"did not "
         "answer over ADB\"."),
        ("New", "A stuck emulator is restarted",
         "If the emulator doesn't answer, COCFARM closes it and starts it again, up to three times, before "
         "stopping."),
        ("Improved", "The game is restarted after a failed round",
         "Something over the game (like an emulator's ad) is cleared by closing the game and opening it again. "
         "After three failed rounds in a row the bot stops and tells you why."),
        ("Fixed", "Messages fit in the window",
         "A long message, like a stop with its reason, no longer runs off the edge of the COCFARM window."),
        ("Improved", "A tidier log", "Technical details only the log file needs no longer show in the window."),
    ],
    "0.9.8": [
        ("Fixed", "Every hero goes out again",
         "The trees behind the troop bar could look like a hero's health bar, so a hero (often the Royal Champion) "
         "was taken as already placed and left out."),
        ("Fixed", "Fewer bases skipped as unreadable",
         "Loot numbers over snow, trees or a bright wall edge are read instead of skipped, and no longer misread "
         "(a gold of 1, or dark elixir taken as none)."),
        ("Fixed", "Requested spells are donated",
         "When a request names the units it wants, the spells it asks for are given along with the troops."),
        ("Fixed", "Donations by Clan Castle level on LDPlayer",
         "The requester's Clan Castle room (like 0/50) is read again, so your armies by Clan Castle level are used."),
        ("Improved", "Commas in amounts as you type", "10000000 shows as 10,000,000, so an extra zero stands out."),
        ("Improved", "Warning for loot minimums no base meets",
         "A minimum like 10,000,000 gold (an extra zero, say) is flagged in Settings, on the Dashboard and in the "
         "log, since it makes the bot skip every base."),
        ("Fixed", "Searching no longer stops with Next on screen",
         "The bot could give up waiting for the Next button while it was showing."),
        ("Fixed", "Battle is tapped again if the menu doesn't open",
         "After an attack, a tap on Battle that the game missed no longer ends the round."),
    ],
    "0.9.7": [
        ("Improved", "Troops are placed exactly",
         "Each card is tapped once per troop left, so spare taps no longer drop the next troop or a hero."),
        ("Fixed", "Troop counts are read correctly", "Counts like x68 and x7 on the cards were sometimes misread."),
        ("Fixed", "Heroes in big armies",
         "When the troop bar scrolls, a hero already out isn't tapped again (which used its ability early), "
         "and abilities still fire for heroes scrolled out of view."),
        ("Fixed", "Pop-up windows",
         "What's new and Accounts no longer stop you moving COCFARM, and What's new closes when you click outside it."),
    ],
    "0.9.6": [
        ("New", "Donations by Clan Castle level",
         "Each request gets troops that fit the requester's Clan Castle. Choose them in Home village → Clan → "
         "Armies by Clan Castle level."),
        ("Improved", "Donations fill what's on screen",
         "Only the requests you can see in chat are filled, and Fill the rest uses up the space left."),
        ("Improved", "The Dashboard explains itself", "It says what Start will do, and why and when the bot stopped."),
        ("Improved", "History shows the newest attacks first", ""),
        ("Improved", "Some settings moved",
         "Phone alerts are under Advanced → Alerts, and rarely used attack settings are folded away on "
         "Home village → Attacking."),
        ("Fixed", "No upgrades during Goblin events",
         "Nothing is upgraded while the Goblin Builder or Goblin Researcher is in the village."),
        ("Fixed", "LDPlayer sign-in and ports",
         "The sign-in screen is noticed, and another emulator using COCFARM's port is closed for you."),
    ],
    "0.9.5": [
        ("New", "Clan Capital raids (beta)", "Raid on its own Raid Weekend tab."),
        ("Fixed", "Zooming out", "The bot no longer zooms out when the view already is."),
    ],
    "0.9.4": [
        ("New", "Super troop boosts", "Boost super troops with dark elixir. Never with a Super Potion or gems."),
        ("New", "Gravestones are cleared", ""),
        ("Improved", "Loot minimums", "Minimums left at their defaults are set from your storage sizes."),
        ("Improved", "Discord stop messages", "They sum up the run."),
    ],
}


def unseen(state_path: Path | None = None, current: str = __version__,
           first_run: bool = False) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """The notes of the versions since the one last shown, newest first, and
    remember this one as shown. A new player (``first_run``) gets none:
    everything is new to them."""
    state_path = state_path or STATE
    state = _load(state_path)
    seen = state.get("seen")
    if seen == current:
        return []
    state["seen"] = current
    _save(state_path, state)
    if first_run:
        return []
    now = parse_version(current)
    if not seen:  # updated from before these notes: only this version's
        return [(version, lines) for version, lines in NOTES.items() if parse_version(version) == now]
    since = parse_version(seen)
    return [(version, lines) for version, lines in NOTES.items() if since < parse_version(version) <= now]


def latest(current: str = __version__) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """The newest notes up to this version (Advanced → Updates → What's new)."""
    now = parse_version(current)
    return [(version, lines) for version, lines in NOTES.items() if parse_version(version) <= now][:1]
