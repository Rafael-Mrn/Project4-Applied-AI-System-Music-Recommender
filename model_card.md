# 🎧 Model Card: Music Recommender Simulation

## 1. Model Name  

Give your model a short, descriptive name.  
Example: **VibeFinder 1.0**  

---

## 2. Intended Use  

Describe what your recommender is designed to do and who it is for. 

Prompts:  

- What kind of recommendations does it generate  
- What assumptions does it make about the user  
- Is this for real users or classroom exploration  

---

## 3. How the Model Works  

Explain your scoring approach in simple language.  

Prompts:  

- What features of each song are used (genre, energy, mood, etc.)  
- What user preferences are considered  
- How does the model turn those into a score  
- What changes did you make from the starter logic  

Avoid code here. Pretend you are explaining the idea to a friend who does not program.

---

## 4. Data  

Describe the dataset the model uses.  

Prompts:  

- How many songs are in the catalog  
- What genres or moods are represented  
- Did you add or remove data  
- Are there parts of musical taste missing in the dataset  

---

## 5. Strengths  

Where does your system seem to work well  

Prompts:  

- User types for which it gives reasonable results  
- Any patterns you think your scoring captures correctly  
- Cases where the recommendations matched your intuition  

---

## 6. Limitations and Bias 

Where the system struggles or behaves unfairly. 

Prompts:  

- Features it does not consider  
- Genres or moods that are underrepresented  
- Cases where the system overfits to one preference  
- Ways the scoring might unintentionally favor some users  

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

How you checked whether the recommender behaved as expected. 

Prompts:  

- Which user profiles you tested  
- What you looked for in the recommendations  
- What surprised you  
- Any simple tests or comparisons you ran  

No need for numeric metrics unless you created some.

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

Ideas for how you would improve the model next.  

Prompts:  

- Additional features or preferences  
- Better ways to explain recommendations  
- Improving diversity among the top results  
- Handling more complex user tastes  

---

## 9. Personal Reflection  

A few sentences about your experience.  

Prompts:  

- What you learned about recommender systems  
- Something unexpected or interesting you discovered  
- How this changed the way you think about music recommendation apps  
