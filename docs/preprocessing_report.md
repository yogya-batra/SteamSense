# Steam Review Dataset Preprocessing Report

## Executive Summary

- **Total Processed Reviews**: 50,000
- **Empty Cleaned Reviews**: 195 (0.39%)
- **Average Original Review Length**: 300.68 characters (54.79 words)
- **Average Cleaned Review Length**: 182.56 characters (29.87 words)

## Preprocessing Pipeline Details

The text preprocessing pipeline performs the following transformation steps:
1. Whitespace stripping & input validation
2. URL removal (HTTP/HTTPS/WWW/FTP)
3. HTML entity unescaping & HTML tag removal
4. Lowercase normalization
5. Punctuation removal (preserving internal apostrophes in contractions, numbers, emojis)
6. Whitespace normalization
7. NLTK tokenization (`word_tokenize`)
8. Stopword removal (strictly retaining sentiment-critical negation terms: *not, no, never, don't, etc.*)
9. WordNet lemmatization (verbs fallback to nouns)

## Representative Before & After Examples

### Example 1 (Game: Dear Esther | Score: 1)

**Before Preprocessing:**
```text
Poetic, beautiful, and a work of art.  
```

**After Preprocessing:**
```text
poetic beautiful work art
```

### Example 2 (Game: Starbound | Score: 1)

**Before Preprocessing:**
```text
Very good game but feels like it's missing something. Has a cool Minecraft survival feel, also space exploration and ship upgrading are cool features. Boss fights are solid and fun. Survival is not the whole basis of the game but I spent a good hour learning the game and another 2 hours trying to get off the first planet. Once you fix your ship and acquire fuel, space exploration feels pretty fun. Fuel is a little of a burden to get, but when you get a abundance of it you are pretty much set. Has ok survival game elements. Multiplayer is very exciting, but you have to join servers if you don't want to set up a server. I recommend the iLoveBacons server (Website:  http:// http://ilovebacons.com/   ) Otherwise Starbound has great customization as long as you know how to code. Some examples are custom armor, songs , and weapons. Overall, great game 7.5 out of 10 good game to play with friends.
```

**After Preprocessing:**
```text
good game feel like miss something cool minecraft survival feel also space exploration ship upgrade cool feature bos fight solid fun survival not whole basis game spend good hour learn game another 2 hour try get first planet fix ship acquire fuel space exploration feel pretty fun fuel little burden get get abundance pretty much set ok survival game element multiplayer excite join server not want set server recommend ilovebacons server website http otherwise starbound great customization long know code example custom armor song weapon overall great game 7 5 10 good game play friend
```

### Example 3 (Game: LUFTRAUSERS | Score: 1)

**Before Preprocessing:**
```text
Fast paced plane shooting game and yeah it's roguelike. Your main objective is to finish all the missions &amp; gain scores to max your level.  You're not only fighting a plane, you also fight boats. There are many types of enemies you have to fight with. The difficulties went higher overtime so it's hard to survive longer.  Each time you finish a missions or level up you gain new parts for your plane. Each part has different attributes and you can match them up to create a new plane types. There are 125 types of planes that you can pilot.  There is also SFMT mode which is insane difficulty mode that make this game more challenging. If you're up for the challenge then grab this game.
```

**After Preprocessing:**
```text
fast pace plane shoot game yeah roguelike main objective finish mission gain score max level not fight plane also fight boat many type enemy fight difficulty go higher overtime hard survive longer time finish mission level gain new part plane part different attribute match create new plane type 125 type plan pilot also sfmt mode insane difficulty mode make game challenge challenge grab game
```

### Example 4 (Game: Final Fantasy III (3D Remake) | Score: 1)

**Before Preprocessing:**
```text
If you enjoy Final Fantasy for it's game play and job system then this is the game for you. It's the first of it's kind, Final Fantasy 5 being the 'other one' and Final Fantasy X-2 being the 'other, other one' but let's not taint this review with talks of that new age garbage.  The game is simple, it's fun, has an in game map so you can't really get lost and was completely dumbed down from it's NES counterpart so just about anyone can finish it... including small rodents.  Music is decent... only a couple tracks really stand out, it's not Nobou's best work but it was his early stuff... Final Fantasy IV and VI made up for it...  Again, if you hate job systems and grinding, stay away from this game. I prefer Final Fantasy V over this entry because it had a much better plot and the job system had evolved by that point so you could mix job abilities but it's still fun to change your characters appearance and play dress up... keeps it fresh.
```

**After Preprocessing:**
```text
enjoy final fantasy game play job system game first kind final fantasy 5 one final fantasy x 2 one let not taint review talk new age garbage game simple fun game map ca not really get lose completely dumbed ne counterpart anyone finish include small rodent music decent couple track really stand not nobou best work early stuff final fantasy iv vi make hate job system grind stay away game prefer final fantasy v entry much better plot job system evolve point could mix job ability still fun change character appearance play dress keep fresh
```

### Example 5 (Game: BioShock Infinite | Score: 1)

**Before Preprocessing:**
```text
Really fun FPS, intricate story, good graphics with reasonable demands. Bioshock Infinite is a great game that you will cherish every moment of. 9/10 Would play again.
```

**After Preprocessing:**
```text
really fun fps intricate story good graphic reasonable demand bioshock infinite great game cherish every moment 9 10 would play
```

### Example 6 (Game: Awkward Dimensions Redux | Score: 1)

**Before Preprocessing:**
```text
Unplayable. Waste of internet. Boring. 9/10
```

**After Preprocessing:**
```text
unplayable waste internet bore 9 10
```

### Example 7 (Game: Machinarium | Score: 1)

**Before Preprocessing:**
```text
Amazing art, good soundtrack and original puzzles. A great game overall, too bad it's really short.
```

**After Preprocessing:**
```text
amaze art good soundtrack original puzzle great game overall bad really short
```

### Example 8 (Game: Dota 2 | Score: 1)

**Before Preprocessing:**
```text
BEST GAME EVA AS LONG AS YOU ARE NOT NOOP
```

**After Preprocessing:**
```text
best game eva long not noop
```
