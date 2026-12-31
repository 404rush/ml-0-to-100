---
title: "Project 7: Movie recommendations"
description: Build a recommender from ratings, compare it with a list of popular movies, and learn how to score a ranking.
---

# Project 7: Movie recommendations

[Open in Colab](https://colab.research.google.com/github/404rush/ml-0-to-100/blob/main/notebooks/07-movie-recommendations.ipynb) · [Starter notebook](https://github.com/404rush/ml-0-to-100/blob/main/notebooks/07-movie-recommendations.ipynb) · [Solution notebook](https://github.com/404rush/ml-0-to-100/blob/main/solutions/07-movie-recommendations.ipynb) · [Solution as .py](https://github.com/404rush/ml-0-to-100/blob/main/solutions/07-movie-recommendations.py)

| | |
|---|---|
| You build | A function that suggests ten movies for a user, and one that finds movies similar to a given one |
| You learn | User-item tables, similarity, collaborative filtering, ranking metrics, cold start |
| Data | MovieLens small, 100,836 ratings by 610 users |
| Time | 6 to 8 days, about an hour a day |
| Before this | [Project 3](03-spam-messages.md) (for sparse tables) and [Project 5](05-bike-rentals.md) (for splits in time order) |

This is a different kind of problem. There is no column to predict and no single right answer. The goal is a short list with the most promising items at the top.

The idea of this project is collaborative filtering: people who agreed in the past will often agree again. You do not need to know anything about the movies. The ratings are enough.

---

## Day 1: Load and look

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = "https://raw.githubusercontent.com/404rush/ml-0-to-100/main/data/"

ratings = pd.read_csv(DATA + "movielens_ratings.csv")
movies = pd.read_csv(DATA + "movielens_movies.csv")

print(ratings.head(3))
print()
print(movies.head(3))
print()
print(ratings["userId"].nunique(), "users,", ratings["movieId"].nunique(), "rated movies")
```

```text title="Output"
   userId  movieId  rating  timestamp
0       1        1     4.0  964982703
1       1        3     4.0  964981247
2       1        6     4.0  964982224

   movieId                    title  \
0        1         Toy Story (1995)
1        2           Jumanji (1995)
2        3  Grumpier Old Men (1995)

                                        genres
0  Adventure|Animation|Children|Comedy|Fantasy
1                   Adventure|Children|Fantasy
2                               Comedy|Romance

610 users, 9724 rated movies
```

Ratings go from 0.5 to 5 stars. `timestamp` is the time of the rating, counted in seconds since 1 January 1970. `nunique()` counts the different values.

### Task 1.1: How full is the table?

Imagine a table with one row per user and one column per movie. What share of its cells has a rating?

<details markdown="1">
<summary>Solution</summary>

```python
cells = ratings["userId"].nunique() * ratings["movieId"].nunique()
print(f"Filled: {len(ratings) / cells:.1%}")
```

```text title="Output"
Filled: 1.7%
```

More than 98% of the table is empty, and this is a small and friendly dataset. An empty cell does not mean that the user dislikes the movie. Most likely they never saw it or never got around to rating it.

</details>

### Task 1.2: The long tail

How many ratings does each movie have? Print the median, and the share of all ratings that goes to the 500 most rated movies.

<details markdown="1">
<summary>Solution</summary>

```python
per_movie = ratings["movieId"].value_counts()

print("Median ratings per movie:", per_movie.median())
print("Movies with one rating:", (per_movie == 1).sum())
print(f"Share of the top 500 movies: {per_movie.head(500).sum() / len(ratings):.0%}")

plt.figure(figsize=(8, 4))
plt.plot(per_movie.to_numpy())
plt.title("Ratings per movie, from most to least rated")
plt.xlabel("Movies in order")
plt.ylabel("Number of ratings")
plt.show()
```

![A steep curve. A few movies have hundreds of ratings, thousands have almost none](../assets/figures/p07-tail.png)

```text title="Output"
Median ratings per movie: 3.0
Movies with one rating: 3446
Share of the top 500 movies: 43%
```

A few hits get most of the attention, and thousands of movies have one or two ratings. This shape is called a long tail. For a movie with one rating you can hardly say which others are similar.

</details>

---

## Day 2: Split and choose a goal

What should the recommender do? Suggest movies the user will like. Call a movie liked if it got 4 stars or more.

You also need to hide something to test on. For each user, the first 80% of their ratings in time are for training, the next 10% for validation and the last 10% for the test. That is closer to real use than a random split: you know what someone rated before and guess what they rate next.

```python
ratings = ratings.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)

position = ratings.groupby("userId").cumcount()
count = ratings.groupby("userId")["movieId"].transform("count")
share = position / count

train = ratings[share < 0.8]
validation = ratings[(share >= 0.8) & (share < 0.9)]
test = ratings[share >= 0.9]

print(len(train), len(validation), len(test))
```

```text title="Output"
80896 10122 9818
```

- `cumcount()` numbers the rows inside each group: 0, 1, 2 and so on.
- `transform("count")` puts the size of the group on each of its rows.

With a random split you would learn from later ratings to predict earlier ones.

The split has a weak spot. The time is the moment of the rating, not the evening the movie was watched, and about half of the users entered all their ratings within one hour. So "later" often means a few minutes later. Keep that in mind when you read the scores.

### The user-item matrix

Give each user a row number and each movie a column number, and put a 1 where the user liked the movie. Since nearly all cells are empty, use a sparse matrix as in Project 3.

```python
from scipy.sparse import csr_matrix

user_ids = np.sort(ratings["userId"].unique())
movie_ids = np.sort(ratings["movieId"].unique())
user_row = {user: row for row, user in enumerate(user_ids)}
movie_column = {movie: column for column, movie in enumerate(movie_ids)}


def liked_matrix(table):
    liked = table[table["rating"] >= 4]
    rows = liked["userId"].map(user_row).to_numpy()
    columns = liked["movieId"].map(movie_column).to_numpy()
    ones = np.ones(len(liked))
    return csr_matrix((ones, (rows, columns)), shape=(len(user_ids), len(movie_ids)))


train_liked = liked_matrix(train)
print(train_liked.shape, "with", int(train_liked.sum()), "likes")
```

```text title="Output"
(610, 9724) with 39348 likes
```

`enumerate` gives each item together with its position. The two dictionaries translate IDs into row and column numbers.

---

## Day 3: How to score a list

The model returns ten movies. Compare them with what the user really liked later.

| Metric | Question |
|---|---|
| Precision@10 | What share of the ten suggestions did the user like later? |
| Recall@10 | What share of the movies they liked later is in the ten? |
| Hit rate@10 | Did at least one suggestion hit? |

"@10" means that only the first ten places count.

### Task 3.1: By hand

You suggest movies A to J. Later the user likes B, F, X and Y. Work out all three metrics.

<details markdown="1">
<summary>Solution</summary>

B and F are hits. Precision@10 is 2 / 10 = 0.2. Recall@10 is 2 / 4 = 0.5. The hit rate for this user is 1, because there is at least one hit.

</details>

### The scoring function

Every recommender in this project returns a table of scores with one row per user and one column per movie. This function hides the movies the user already rated, takes the ten best and computes the metrics.

```python
def seen_matrix(table):
    seen = np.zeros((len(user_ids), len(movie_ids)), dtype=bool)
    seen[table["userId"].map(user_row), table["movieId"].map(movie_column)] = True
    return seen


def top_movies(scores, seen, size=10):
    scores = np.where(seen, -np.inf, scores)
    return np.argsort(-scores, axis=1, kind="stable")[:, :size]


results = {}


def evaluate(name, scores, seen, future):
    truth = liked_matrix(future).toarray().astype(bool)
    has_likes = truth.any(axis=1)
    top = top_movies(scores, seen)
    hits = np.take_along_axis(truth, top, axis=1)[has_likes]

    results[name] = {
        "precision@10": hits.mean(),
        "recall@10": (hits.sum(axis=1) / truth[has_likes].sum(axis=1)).mean(),
        "hit rate@10": hits.any(axis=1).mean(),
        "variety": len(np.unique(top)),
    }
    print(name, {key: round(float(value), 3) for key, value in results[name].items()})


train_seen = seen_matrix(train)
```

You do not have to follow every line of this. It is enough to know what goes in and what comes out.

- `np.where(seen, -np.inf, scores)` gives seen movies the lowest possible score, so they never reach the top.
- `np.argsort(-scores)` returns the column numbers from the highest score to the lowest.
- `np.take_along_axis` looks up for each suggestion whether it is in the truth table.
- Users who liked nothing in the later period are left out, because they have no right answer.
- "variety" counts how many different movies are suggested to all users together. You will need it soon.

---

## Day 4: The popularity baseline

### Task 4.1: Recommend the hits

Suggest the movies with the most likes in training, the same for everyone (apart from movies they have already seen). Evaluate it on the validation period.

Later steps use `likes_per_movie`, an array with one number per column.

<details markdown="1">
<summary>Hint</summary>

The score of a movie is its column sum in `train_liked`. `np.tile(row, (n, 1))` repeats one row n times.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
likes_per_movie = np.asarray(train_liked.sum(axis=0)).ravel()
popularity_scores = np.tile(likes_per_movie, (len(user_ids), 1))

evaluate("Popularity", popularity_scores, train_seen, validation)

best = pd.Series(likes_per_movie, index=movie_ids).nlargest(5)
print(movies.set_index("movieId").loc[best.index, "title"].to_string(index=False))
```

```text title="Output"
Popularity {'precision@10': 0.036, 'recall@10': 0.058, 'hit rate@10': 0.223, 'variety': 91.0}
Shawshank Redemption, The (1994)
             Forrest Gump (1994)
             Pulp Fiction (1994)
              Matrix, The (1999)
Silence of the Lambs, The (1991)
```

A precision below 0.04 looks terrible. Remember what it counts: the user must happen to watch and like exactly this movie in one short period, out of more than 9,000. A good suggestion they never got to counts as a miss. So use these numbers to compare models and do not read them alone.

Popularity is a strong baseline, and it is boring. It suggests a tiny set of movies that most people know already.

</details>

---

## Day 5: Similar movies

Two movies are similar if the same people liked them. Each movie is a column of 0s and 1s, and you compare columns with the cosine similarity:

$$
\text{similarity} = \frac{\text{people who liked both}}{\sqrt{\text{likes of A}} \cdot \sqrt{\text{likes of B}}}
$$

It is 1 if exactly the same people liked both, and 0 if nobody did. The division matters. Without it, a hit would look similar to everything, simply because so many people liked it.

### Task 5.1: By hand

Movie A has 100 likes, movie B has 25, and 20 people liked both. What is the similarity?

<details markdown="1">
<summary>Solution</summary>

20 / (√100 × √25) = 20 / (10 × 5) = 0.4.

</details>

```python
from sklearn.metrics.pairwise import cosine_similarity

movie_similarity = cosine_similarity(train_liked.T)
print(movie_similarity.shape)

titles = movies.set_index("movieId")["title"]
print(titles[1])
```

```text title="Output"
(9724, 9724)
Toy Story (1995)
```

`.T` swaps rows and columns, so movies become the rows that are compared. `titles` looks up the title for a movie ID.

This table has one row and one column for every movie, almost 95 million numbers, and takes about 750 MB of memory. If your computer is short of memory, close other programs first or use Colab.

### Task 5.2: A "more like this" function

Write `similar_movies(title_part, size=5)` that finds the first movie whose title contains the text and returns the most similar movies. Leave out movies with fewer than 20 likes. Try "Toy Story" and "Godfather, The (1972)".

<details markdown="1">
<summary>Hint</summary>

`movies["title"].str.contains(title_part, regex=False)` searches in the titles. Without `regex=False`, the brackets in "(1972)" would be read as a pattern.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
def similar_movies(title_part, size=5):
    found = movies[movies["title"].str.contains(title_part, regex=False)]
    movie_id = found["movieId"].iloc[0]
    column = movie_column[movie_id]

    similarity = pd.Series(movie_similarity[column], index=movie_ids)
    similarity = similarity[likes_per_movie >= 20].drop(movie_id, errors="ignore")
    best = similarity.nlargest(size)

    print("Like", titles[movie_id])
    return pd.DataFrame({"title": titles[best.index].to_numpy(), "similarity": best.to_numpy().round(2)})


print(similar_movies("Toy Story"))
print()
print(similar_movies("Godfather, The (1972)"))
```

```text title="Output"
Like Toy Story (1995)
                                               title  similarity
0                                 Toy Story 2 (1999)        0.50
1          Star Wars: Episode IV - A New Hope (1977)        0.46
2                            Sixth Sense, The (1999)        0.43
3                               Jurassic Park (1993)        0.43
4  Star Wars: Episode V - The Empire Strikes Back...        0.42

Like Godfather, The (1972)
                                       title  similarity
0             Godfather: Part II, The (1974)        0.76
1                          Goodfellas (1990)        0.55
2                        Pulp Fiction (1994)        0.54
3                      Reservoir Dogs (1992)        0.53
4  Star Wars: Episode IV - A New Hope (1977)        0.53
```

Nobody told the model what a mafia film is. It only saw which movies the same people like. The limit of 20 likes is there because two movies with a single common fan would get a similarity of 1.

</details>

---

## Day 6: Personal recommendations

Item-based collaborative filtering goes like this. For each movie the user has not seen, add up its similarity to all the movies they liked. A movie that is similar to many of your favourites gets a high score.

With matrices this is one multiplication: likes times similarity.

```python
item_scores = train_liked @ movie_similarity
evaluate("Item-based", item_scores, train_seen, validation)
```

```text title="Output"
Item-based {'precision@10': 0.05, 'recall@10': 0.095, 'hit rate@10': 0.322, 'variety': 533.0}
```

`@` is matrix multiplication. It does the adding up for all users at once.

### Task 6.1: User-based

Turn the idea around. Compare users with each other, then recommend what similar users liked. Keep only the 50 most similar users for each user, and evaluate.

Put it in a function `user_based_scores(liked, neighbours)` that returns the table of scores, and keep its result for 50 neighbours as `user_scores`. Later steps use both.

<details markdown="1">
<summary>Hint</summary>

1. `cosine_similarity(train_liked)` compares rows, which are users.
2. Set the diagonal to 0 so that nobody is their own neighbour.
3. Sort each row to find the 50th largest value, and set everything below it to 0.
4. Multiply: similarity @ likes.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
def user_based_scores(liked, neighbours):
    similarity = cosine_similarity(liked)
    np.fill_diagonal(similarity, 0)
    limit = np.sort(similarity, axis=1)[:, -neighbours]
    similarity = np.where(similarity >= limit.reshape(-1, 1), similarity, 0)
    return similarity @ liked.toarray()


user_scores = user_based_scores(train_liked, neighbours=50)
evaluate("User-based, 50 neighbours", user_scores, train_seen, validation)
```

```text title="Output"
User-based, 50 neighbours {'precision@10': 0.052, 'recall@10': 0.095, 'hit rate@10': 0.322, 'variety': 246.0}
```

`[:, -neighbours]` takes one value from each sorted row, the limit for that user. `reshape(-1, 1)` stands these limits up as a column, so that each row is compared with its own limit.

</details>

### Task 6.2: How many neighbours?

Try 10, 25, 100 and 200 neighbours on the validation period. Then print all results in one table.

<details markdown="1">
<summary>Solution</summary>

```python
for neighbours in [10, 25, 100, 200]:
    scores = user_based_scores(train_liked, neighbours)
    evaluate(f"User-based, {neighbours} neighbours", scores, train_seen, validation)

print()
print(pd.DataFrame(results).T.round(3))
```

```text title="Output"
User-based, 10 neighbours {'precision@10': 0.049, 'recall@10': 0.095, 'hit rate@10': 0.324, 'variety': 514.0}
User-based, 25 neighbours {'precision@10': 0.051, 'recall@10': 0.096, 'hit rate@10': 0.331, 'variety': 330.0}
User-based, 100 neighbours {'precision@10': 0.052, 'recall@10': 0.092, 'hit rate@10': 0.319, 'variety': 192.0}
User-based, 200 neighbours {'precision@10': 0.051, 'recall@10': 0.091, 'hit rate@10': 0.304, 'variety': 139.0}

                            precision@10  recall@10  hit rate@10  variety
Popularity                         0.036      0.058        0.223     91.0
Item-based                         0.050      0.095        0.322    533.0
User-based, 50 neighbours          0.052      0.095        0.322    246.0
User-based, 10 neighbours          0.049      0.095        0.324    514.0
User-based, 25 neighbours          0.051      0.096        0.331    330.0
User-based, 100 neighbours         0.052      0.092        0.319    192.0
User-based, 200 neighbours         0.051      0.091        0.304    139.0
```

Both personal methods beat popularity, and they suggest far more different movies. So lesser known movies are shown to somebody too.

The differences between the neighbour numbers are small, and with about 600 users a part of them is luck. Choose something in the middle.

</details>

---

## Day 7: Test and use it

### Task 7.1: Final test

Build the user-based model with 50 neighbours again, now from training and validation together. Evaluate it and the popularity baseline on the test period. Clear `results` first.

Later steps use `past` (both tables together), `past_seen`, `past_popularity` and `final_scores`.

<details markdown="1">
<summary>Solution</summary>

```python
results = {}
past = pd.concat([train, validation])
past_liked = liked_matrix(past)
past_seen = seen_matrix(past)

past_popularity = np.tile(np.asarray(past_liked.sum(axis=0)).ravel(), (len(user_ids), 1))
final_scores = user_based_scores(past_liked, neighbours=50)

evaluate("Popularity", past_popularity, past_seen, test)
evaluate("User-based, 50 neighbours", final_scores, past_seen, test)
```

```text title="Output"
Popularity {'precision@10': 0.03, 'recall@10': 0.051, 'hit rate@10': 0.202, 'variety': 101.0}
User-based, 50 neighbours {'precision@10': 0.046, 'recall@10': 0.086, 'hit rate@10': 0.295, 'variety': 258.0}
```

Compare the two lines with each other. The personal model finds clearly more. The absolute values depend on how long the test period is, so do not compare them with numbers from other articles.

</details>

### Task 7.2: A function for one user

Write `recommend(user_id, size=5)` that prints three movies the user rated highest and the suggestions. Try user 1 and one more.

<details markdown="1">
<summary>Solution</summary>

```python
def recommend(user_id, size=5):
    favourites = past[past["userId"] == user_id].nlargest(3, "rating")
    print("User", user_id, "likes:", "; ".join(titles[favourites["movieId"]]))

    row = user_row[user_id]
    columns = top_movies(final_scores[[row]], past_seen[[row]], size)[0]
    for column in columns:
        print("  try:", titles[movie_ids[column]])


recommend(1)
recommend(33)
```

```text title="Output"
User 1 likes: Star Wars: Episode VI - Return of the Jedi (1983); Bambi (1942); Gladiator (2000)
  try: Terminator 2: Judgment Day (1991)
  try: Terminator, The (1984)
  try: Godfather, The (1972)
  try: Aliens (1986)
  try: Die Hard (1988)
User 33 likes: Indochine (1992); Usual Suspects, The (1995); Like Water for Chocolate (Como agua para chocolate) (1992)
  try: Seven (a.k.a. Se7en) (1995)
  try: Star Wars: Episode IV - A New Hope (1977)
  try: Dances with Wolves (1990)
  try: Jurassic Park (1993)
  try: Four Weddings and a Funeral (1994)
```

</details>

### Task 7.3: A new user

Someone signs up and has rated nothing. What does your model suggest? What would you do instead?

<details markdown="1">
<summary>Answer</summary>

All similarities are 0, so all scores are 0 and the list is just the first movies in the table. This is the cold start problem. The same happens with a new movie: without ratings, nobody gets it suggested.

Usual ways out:

- Show popular movies until there are enough ratings.
- Ask the new user to pick a few favourites.
- For a new movie, use what you know about it, such as genre, director or description. That is called content-based filtering, and the TF-IDF from Project 3 works for the descriptions.

</details>

### Task 7.4: Handle the cold start

Write `recommend_safely(user_id, size=5)` that returns popular movies for a user the system does not know.

<details markdown="1">
<summary>Solution</summary>

```python
def recommend_safely(user_id, size=5):
    if user_id in user_row:
        row = user_row[user_id]
        columns = top_movies(final_scores[[row]], past_seen[[row]], size)[0]
    else:
        columns = np.argsort(-past_popularity[0], kind="stable")[:size]
    return [titles[movie_ids[column]] for column in columns]


print("Known user:", recommend_safely(1, size=3))
print("New user:  ", recommend_safely(99999, size=3))
```

```text title="Output"
Known user: ['Terminator 2: Judgment Day (1991)', 'Terminator, The (1984)', 'Godfather, The (1972)']
New user:   ['Shawshank Redemption, The (1994)', 'Pulp Fiction (1994)', 'Forrest Gump (1994)']
```

</details>

---

<details markdown="1">
<summary>Optional: matrix factorisation</summary>

Matrix factorisation describes each user and each movie with a few numbers, called factors. One factor may turn out to mean "likes old films", another "likes action". Nobody names them, the method finds them. The score is high when the numbers of a user and a movie fit together.

```python
from sklearn.decomposition import TruncatedSVD

results = {}
evaluate("User-based, 50 neighbours", user_scores, train_seen, validation)

for factors in [10, 30, 100]:
    svd = TruncatedSVD(n_components=factors, random_state=42)
    user_factors = svd.fit_transform(train_liked)
    evaluate(f"SVD, {factors} factors", user_factors @ svd.components_, train_seen, validation)
```

```text title="Output"
User-based, 50 neighbours {'precision@10': 0.052, 'recall@10': 0.095, 'hit rate@10': 0.322, 'variety': 246.0}
SVD, 10 factors {'precision@10': 0.056, 'recall@10': 0.102, 'hit rate@10': 0.361, 'variety': 336.0}
SVD, 30 factors {'precision@10': 0.051, 'recall@10': 0.102, 'hit rate@10': 0.347, 'variety': 474.0}
SVD, 100 factors {'precision@10': 0.04, 'recall@10': 0.092, 'hit rate@10': 0.312, 'variety': 706.0}
```

With 10 factors it does a little better than the neighbours. With too many it starts to memorise single likes, which is overfitting again. The big advantage is size. For millions of users you cannot store all pairs of users, but you can store 30 numbers for each.

</details>

---

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Suggesting movies the user has already seen | Useless list. Always filter |
| Treating an empty cell as "does not like" | Most movies were simply never seen |
| Random split instead of time | You use the future to guess the past |
| Measuring only rating errors such as RMSE | A list needs good order at the top, and RMSE does not measure that |
| No popularity baseline | You cannot tell whether personalising helps |

## Check yourself

<details markdown="1">
<summary>What is the difference between user-based and item-based?</summary>

User-based looks for people like you and suggests what they liked. Item-based looks for movies like the ones you liked.

</details>

<details markdown="1">
<summary>Why divide by the square roots in the cosine similarity?</summary>

So that popular movies do not look similar to everything only because many people liked them.

</details>

<details markdown="1">
<summary>A shop recommends only bestsellers. Precision is good. What is the problem?</summary>

Customers would have found those anyway. Niche products never get shown, collect no data, and so never get recommended. Look at how many different items are suggested too.

</details>

<details markdown="1">
<summary>Why can the test not show whether people would like a movie they never saw?</summary>

There is no rating for it, so a good suggestion counts as a miss. Companies test this by showing the suggestions to a random part of their users, which is called an A/B test.

</details>

## Limits of this model

- The split puts each user's own ratings in order, but not all users on one calendar. The model learns from ratings that other people gave after the moment it is tested on, which a real system could not do.
- 610 users who chose to join a movie site do not stand for everybody.
- The ratings end in 2018, so newer movies do not exist for the model.
- Recommenders feed on themselves. People watch what is suggested, and the data then says that they like it.
- Ratings can reveal private things about a person, even without a name. Handle them like other personal data.

## Checklist

- [ ] I can say how empty the user-item table is and why
- [ ] I split each user's ratings by time
- [ ] I can work out precision@10 and recall@10 by hand
- [ ] I set a popularity baseline
- [ ] I computed a cosine similarity by hand
- [ ] I built item-based and user-based recommendations
- [ ] I handled a user the system does not know
- [ ] I can name two things the test does not measure

## Try more

- Mix the two: 0.9 × personal score + 0.1 × popularity, with both scaled to 0 to 1. Does it help?
- Use the `genres` column to explain a suggestion: "because you like crime films".

## Data and sources

MovieLens Latest Small. F. Maxwell Harper and Joseph A. Konstan (2015), The MovieLens Datasets: History and Context, ACM TiiS 5(4), [doi.org/10.1145/2827872](https://doi.org/10.1145/2827872). GroupLens allows sharing it under the same terms and does not allow commercial use without permission. The terms are in `data/MOVIELENS_README.txt`. The files here are unchanged copies of `ratings.csv` and `movies.csv`.

Pocket ML sheets for this project: [similarity search](https://pocket-ml.vercel.app/#/nlp/similarity-search), [NumPy linear algebra](https://pocket-ml.vercel.app/#/numpy/linear-algebra), [dimensionality reduction](https://pocket-ml.vercel.app/#/unsupervised/dimensionality-reduction).

Next: [Project 8, Ames house prices](08-ames-houses.md)
