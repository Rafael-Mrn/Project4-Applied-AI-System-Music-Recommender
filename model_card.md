# 🎧 Model Card: Music Recommender Simulation

## 1. Model Name  

**VibeMatch 1.0**

A content-based music recommender.

---

## 2. Intended Use  

It takes one listener's taste and ranks songs from a small catalog. It returns
the top 5 songs, each with a short reason. It assumes the listener has one
favorite genre, one favorite mood, and a target for energy and acousticness. It
does not learn from what other people play. This is a classroom project for
learning, not a real app for real users.

---

## 3. How the Model Works  

Every song has a few traits: its genre, its mood, its energy, and how acoustic
it is. The listener says what they like. The model compares each song to those
likes. It gives points for matches. For numbers like energy, closer is better —
a song right at your target energy gets full points, and points drop as it drifts
away. For genre, an exact match gets full points, and a close cousin (like pop
and indie pop) gets half. Some traits count more than others. Mood counts the
most, then genre, then energy, then acousticness, then tempo. The model adds up
the points into one score. Then it sorts every song from highest to lowest score
and shows the top 5.

The starter code was empty. I built the real scoring rule, added a "genre map" so
similar genres get partial credit, switched the user's taste to number targets,
and added a tie-breaker (using valence and danceability) for songs that score the
same. Tempo is used to keep a steady pace from one song to the next.

---

## 4. Data  

The catalog has 20 songs. It covers 17 genres, like pop, lofi, rock, jazz, edm,
classical, country, metal, and folk. It covers 16 moods, like chill, happy,
intense, melancholy, and playful. The starter file had 10 songs. I added 10 more
to make it more diverse.

A lot of real taste is still missing. There are no lyrics and no language. The
catalog is tiny, so most genres have only one song. The songs also bunch up at
low and high energy, with a gap in the middle. There is no data about what real
people actually listen to.

---

## 5. Strengths  

It works well for listeners with a clear, single taste. The Happy Pop, Chill
Lofi, EDM Hype, and Acoustic Folk profiles all got sensible top 5 lists. Opposite
tastes get opposite songs, which is what you would expect. The genre map is a
nice touch — it groups close styles, so a lofi fan also sees ambient and jazz.
The scores make sense too: a song that matches every trait scores near a perfect
1.0. And every result comes with a plain reason, so you can see why a song was
picked.

---

## 6. Limitations and Bias 

**Weakness discovered: the catalog's uneven distribution creates a filter
bubble that underserves "middle-ground" and rare-taste users.** Our `songs.csv`
is not evenly spread — energy values cluster at the extremes (ten songs below
0.50 and several above 0.75) with a clear gap between 0.55 and 0.72, so a user
who wants *moderate* energy (~0.65) is never within 0.08 of any song and always
scores lower than a low-energy "chill" listener does. The problem compounds with
mood, which we score by exact match only: `chill` appears on three songs while
most moods (melancholy, romantic, aggressive, and so on) appear on just one, so
a rare-mood user can earn full mood credit — 32% of the total score — from a
single track and is stuck with mismatches for the rest of their top 5. I saw
this directly in the adversarial "melancholy + high energy" experiment, where
the only melancholy song landed dead last because one mood match could not
outweigh the genre and energy features that the more-populated part of the
catalog satisfies. In effect the recommender quietly favors the mainstream
archetypes the dataset over-represents (low-energy chill, high-energy pop) and
gives thinner, less relevant results to anyone whose taste sits in the gaps.

---

## 7. Evaluation  

### Profiles I tested

I ran four "clean" archetype listeners and compared their top 5 results:

- **Happy Pop** — likes pop, happy mood, high energy, not acoustic
- **Chill Lofi** — likes lofi, chill mood, low energy, very acoustic
- **EDM Hype** — likes EDM, euphoric mood, very high energy, not acoustic
- **Acoustic Folk** — likes folk, wistful mood, low energy, very acoustic

(I also ran the adversarial/edge-case profiles documented in the README, but the
comparisons below use these four because their preferences are realistic and
easy to reason about.)

### Comparing the profiles — what changed and why it makes sense

**Happy Pop vs. Chill Lofi (complete opposites).** These two share *no* songs in
their top 5. Happy Pop gets bright, upbeat, electric tracks (Sunrise City,
Rooftop Lights); Chill Lofi gets quiet, mellow, acoustic ones (Library Rain,
Spacewalk Thoughts). This makes sense because the two profiles ask for opposite
values on the two features that move the needle most — energy and acousticness —
so there is simply no song that satisfies both.

**EDM Hype vs. Acoustic Folk (loud-electronic vs. quiet-acoustic).** Same story
from the other direction: EDM Hype's list is dominated by loud, low-acoustic,
high-energy songs (Neon Pulse at a perfect 1.00, then Gym Hero), while Acoustic
Folk's list is soft and organic (Paper Boats, then blues and country). The EDM
profile pushes *toward* high energy and *away* from acoustic instruments; the
folk profile does the exact reverse, so their recommendations are mirror images.

**Happy Pop vs. EDM Hype (the surprising overlap).** Unlike the pairs above,
these two *share* several songs — Gym Hero, Sunrise City, and Night Drive Loop
appear in both lists. That is because both listeners want high energy and low
acousticness; they only disagree on genre and mood. So the difference is mostly
at the top (Happy Pop crowns Sunrise City, EDM Hype crowns Neon Pulse), while the
middle of both lists fills up with the same pool of energetic tracks. This shows
the scorer correctly treats "high energy, not acoustic" as common ground between
two otherwise different tastes.

### What surprised me: why "Gym Hero" keeps showing up for "Happy Pop"

The most surprising result was that **Gym Hero — a song we labelled "intense,"
not "happy" — still ranks 3rd for the Happy Pop listener.** Here is the plain
explanation. The system rates every song on a few things at once: its genre, its
mood, how energetic it is, and how acoustic it is — and genre and energy count
for a lot. Gym Hero is a *pop* song with *very high energy*, so it nails two of
the biggest things a Happy Pop fan asked for. The only thing it gets wrong is the
mood. But because there are only two pop songs in the whole catalog, and mood is
just one ingredient among several, that strong "pop + high energy" match is more
than enough to push Gym Hero near the top even though its mood is off. In plain
terms: the system "hears" pop-and-energetic very loudly and treats the wrong mood
as a small deduction — so a workout song keeps sneaking into a happy-pop playlist.
That is valid behavior given how we weighted the features, but it also points
straight at the bias described in section 6: a thin catalog plus heavy genre and
energy weighting lets a song win on the strength of two features while quietly
ignoring a third.

---

## 8. Future Work  

There is a lot I would do next. First, add many more songs and spread them out
evenly, so there is no energy gap. Second, add a "mood map" so close moods (like
chill and relaxed) get partial credit, the same way genres do. Third, let a user
pick more than one favorite genre or mood. Fourth, mix in what other people
listen to (collaborative filtering) so the app can suggest new things, not just
more of the same. Fifth, add a rule that keeps the top 5 varied, so it is not all
one genre.

---

## 9. Personal Reflection    

I learned that a recommender is really just math on a song's traits. You turn
taste into numbers, score each song, and sort. The surprising part was how much
the weights matter. A song can win on genre and energy alone and still get the
mood wrong, like Gym Hero showing up for a Happy Pop fan. Small choices about
weights and data quietly shape what you see. Now when a real app suggests a weird
song, I do not think it is broken. I think about the data and the weights behind
it.
