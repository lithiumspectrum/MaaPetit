# White-Line Patrol Fishing

Patrols the white line laid around a player-built fish pond, stopping to cast whenever a fish shadow shows and walking on after each catch, so every spot along the pond is covered. The line is followed the same way by day and at night, with no color settings.

## Route layout

Exactly the layout used by [Auto Tree Chopping](tree-chopping.md), with the task spots replaced by the pond: **the road runs along the pond's edge**.

```text
Pond  Pond  Pond  Pond
White line  White line  White line  White line
```

- **White line**: pave the road with Tilled Soil Road and print the white Green Field line (Prints tab) along its middle. The road must be one tile wide and continuous; it may turn at right angles (the line turns with it) or run straight.
- **Pond**: place it against the road, close enough that a cast from the road reaches the water; when the road is too far away the fish shadows stay out of cast range and the patrol never stops.
- No side branches and no closed ring; keep furniture and decorations off the road so nothing hides the line.

> [!TIP]
> **Long ponds**: lay one straight road and pick "Turn back and patrol again" under "At the End of the Line" — one pass out and one back costs less camera turning than a full loop.

## Starting

1. In the client, open "Add Task → Fishing, Cooking & Chopping" in the left bar, add and check **White-Line Patrol Fishing**.
2. Have a fishing rod in the tool wheel (it is equipped through `Tab` automatically) and portable food in the quick slot.
3. In game, stand on the white line at the first tile, turn the camera so the line runs up the screen with some clear road ahead, then click Start Task (or press `F10`).

The run equips the rod, locks top-down pitch, and patrols with `W`:

- a reachable fish shadow stops the patrol; it aims and casts, waits for the bite icon, reels in easing off on the red line, then puts the camera back onto the line and walks on;
- the camera turns 90 degrees where the line turns;
- when a tree crown or prop hides a stretch of line, it keeps walking the same direction for one step and picks the line up again.

The task stops at the end of the white line (after one return pass when "turn back" is selected), after the configured time without a catch, when the game reports multiplayer vitality is used up, when stamina cannot be restored by eating, when the catch target or duration is reached, or when you stop it (or press `F11`).

## Options

| Option | Default | Notes |
| --- | --- | --- |
| **Stop-and-Fish Trigger** | `Stop at a fish shadow (Recommended)` | "Stop every fixed distance" ignores shadows and stops every few tiles instead, for ponds where shadows are faint or very dense |
| **Fishing Interval (tiles)** | `3` | Only used by the fixed-distance trigger, 1–20; one tile is about one paving tile |
| **Casts per Spot** | `1 cast (Recommended)` | 2 or 3 also available; the spot ends early once no shadow is left in view |
| **At the End of the Line** | `Finish the task` | "Turn back and patrol again" turns 180 degrees and fishes the same line once more |
| **Planned Catches** | `Unlimited patrol` | Or 20 / 50 / 100 fish, finishing once reached |
| **Stop After No Catch** | `10 minutes` | Keeps an empty pond from being walked forever; the timer restarts on every catch, 0 turns it off |
| **Fish Shadow Priority** | `All fish shadows` | Golden-priority aims at a golden-rim shadow first but still fishes normally without one; golden-only skips ordinary shadows |
| **Custom Stop Conditions** | `Off` | Ends by catch count and maximum duration, whichever comes first |
| **Auto-Eat Food at 0 Stamina** | `On` | Checks stamina while patrolling and before casting, pressing `Z` at 0; stops safely when the food runs out |
| **Log Caught Fish Names** | `On` | Reads pickup notices and new-entry popups and summarizes the haul in the log when the run ends |

## Troubleshooting

- **"No white line under the character"**: stand on the line at the first tile and turn the camera so the line runs up the screen before starting; a large camera offset hides the line.
- **Keeps walking without stopping**: the pond is usually too far from the road, so shadows stay out of cast range. Move the pond one tile closer or switch to "Stop every fixed distance".
- **Stops again and again at the same place**: raise "Casts per Spot" to 2 or more, or check that the pond still has fish.
- **Camera does not return to the line after a cast**: enable "Developer Mode" under Settings → Debug, run it again (each step's frame is saved), then package the log with Settings → Debug → Export Log.
