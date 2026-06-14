"""
╔══════════════════════════════════════════════════════════════════╗
║   Advanced Hybrid Movie Recommendation System                   ║
║   Improvements: LightGCN · GAT · Better Datasets · Metrics     ║
║   Knowledge Graph · XAI · Emotion Analysis · Chatbot           ║
║   RL Adaptation · Multi-Modal Recommendation                    ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ─── Standard Library ────────────────────────────────────────────────────────
import os, io, zipfile, urllib.request, random, time, json, re
from collections import defaultdict

# ─── Third-party ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

import torch
import torch.nn as nn
import torch.nn.functional as F

from sentence_transformers import SentenceTransformer
import streamlit as st

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DATASET DOWNLOAD & PROCESSING (ML-100K + ML-1M support)
# ═══════════════════════════════════════════════════════════════════════════════

DATASET_CONFIGS = {
    "MovieLens 100K (~5 MB)": {
        "url": "http://files.grouplens.org/datasets/movielens/ml-100k.zip",
        "folder": "ml-100k",
        "rating_file": "u.data",
        "item_file": "u.item",
        "sep_ratings": "\t",
        "sep_items": "|",
        "has_timestamp": True,
    },
    "MovieLens 1M (~25 MB)": {
        "url": "http://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "folder": "ml-1m",
        "rating_file": "ratings.dat",
        "item_file": "movies.dat",
        "sep_ratings": "::",
        "sep_items": "::",
        "has_timestamp": True,
    },
    "MovieLens 20M (~190 MB)": {
        "url": "http://files.grouplens.org/datasets/movielens/ml-20m.zip",
        "folder": "ml-20m",
        "rating_file": "ratings.csv",
        "item_file": "movies.csv",
        "sep_ratings": ",",
        "sep_items": ",",
        "has_timestamp": True,
    },
}


@st.cache_data(show_spinner=False)
def download_dataset(dataset_name: str) -> str:
    """
    Download and cache the chosen MovieLens dataset.
    ML-20M is ~190 MB so we stream it in chunks instead of loading
    the whole response into RAM at once.
    """
    cfg = DATASET_CONFIGS[dataset_name]
    folder = cfg["folder"]
    if os.path.exists(folder):
        return folder

    url = cfg["url"]
    st.info(f"Downloading {dataset_name} — this may take a minute …")

    if dataset_name == "MovieLens 20M (~190 MB)":
        # Stream into a temp file to avoid loading 190 MB into RAM
        tmp_path = f"{folder}.zip"
        chunk_size = 1024 * 1024  # 1 MB chunks
        req = urllib.request.urlopen(url)
        with open(tmp_path, "wb") as f:
            while True:
                chunk = req.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
        with zipfile.ZipFile(tmp_path) as z:
            z.extractall()
        os.remove(tmp_path)
    else:
        data = urllib.request.urlopen(url).read()
        zipfile.ZipFile(io.BytesIO(data)).extractall()

    return folder


@st.cache_data(show_spinner=False)
def load_dataset(dataset_name: str):
    """
    Load ratings and item metadata for the chosen dataset.
    Returns: (ratings_df, items_df)
    """
    cfg = DATASET_CONFIGS[dataset_name]
    folder = cfg["folder"]
    rating_path = os.path.join(folder, cfg["rating_file"])
    item_path = os.path.join(folder, cfg["item_file"])

    # ── Ratings ──────────────────────────────────────────────────────────────
    if dataset_name == "MovieLens 100K (~5 MB)":
        ratings = pd.read_csv(
            rating_path, sep=cfg["sep_ratings"],
            names=["user_id", "item_id", "rating", "timestamp"],
            engine="python",
        )
        items_raw = pd.read_csv(
            item_path, sep=r"\|", encoding="latin-1", header=None, engine="python"
        )
        genre_cols = list(range(5, 24))
        items_raw = items_raw[[0, 1] + genre_cols]
        items_raw.columns = ["item_id", "title"] + [f"genre_{i}" for i in range(19)]
        GENRE_NAMES_100K = [
            "unknown","Action","Adventure","Animation","Children","Comedy",
            "Crime","Documentary","Drama","Fantasy","Film-Noir","Horror",
            "Musical","Mystery","Romance","Sci-Fi","Thriller","War","Western",
        ]

        def build_text_100k(row):
            genres = [GENRE_NAMES_100K[i] for i in range(19) if row[f"genre_{i}"] == 1]
            return row["title"] + " | genres: " + (", ".join(genres) if genres else "unknown")

        items_raw["text"] = items_raw.apply(build_text_100k, axis=1)
        items_raw["genres"] = items_raw.apply(
            lambda row: [GENRE_NAMES_100K[i] for i in range(19) if row[f"genre_{i}"] == 1],
            axis=1,
        )

    elif dataset_name == "MovieLens 1M (~25 MB)":
        ratings = pd.read_csv(
            rating_path, sep="::", engine="python",
            names=["user_id", "item_id", "rating", "timestamp"],
        )
        items_raw = pd.read_csv(
            item_path, sep="::", engine="python",
            names=["item_id", "title", "genres_str"], encoding="latin-1",
        )
        items_raw["genres"] = items_raw["genres_str"].str.split("|")
        items_raw["text"] = items_raw["title"] + " | genres: " + items_raw["genres_str"]

    else:  # ML-20M
        # ML-20M uses standard CSV with a header row
        ratings = pd.read_csv(rating_path)
        # Standardise column names (ML-20M uses camelCase)
        ratings = ratings.rename(columns={
            "userId": "user_id", "movieId": "item_id",
            "rating": "rating", "timestamp": "timestamp",
        })

        items_raw = pd.read_csv(item_path)
        items_raw = items_raw.rename(columns={"movieId": "item_id", "title": "title", "genres": "genres_str"})

        # ML-20M genres are pipe-separated strings like "Action|Adventure|Sci-Fi"
        # Replace "(no genres listed)" with "unknown"
        items_raw["genres_str"] = items_raw["genres_str"].replace("(no genres listed)", "unknown")
        items_raw["genres"] = items_raw["genres_str"].apply(
            lambda g: g.split("|") if g != "unknown" else ["unknown"]
        )
        items_raw["text"] = items_raw["title"] + " | genres: " + items_raw["genres_str"]

    return ratings, items_raw


def build_interaction_graph(ratings, min_ratings=5, max_users=1000, max_items=2000):
    """Filter and re-index ratings; return (filtered_df, user_map, item_map)."""
    counts = ratings["user_id"].value_counts()
    ratings = ratings[ratings["user_id"].isin(counts[counts >= min_ratings].index)].copy()
    unique_users = sorted(ratings["user_id"].unique())[:max_users]
    ratings = ratings[ratings["user_id"].isin(unique_users)]
    unique_items = sorted(ratings["item_id"].unique())[:max_items]
    ratings = ratings[ratings["item_id"].isin(unique_items)]
    user_map = {u: i for i, u in enumerate(sorted(ratings["user_id"].unique()))}
    item_map = {m: i for i, m in enumerate(sorted(ratings["item_id"].unique()))}
    ratings["user_idx"] = ratings["user_id"].map(user_map)
    ratings["item_idx"] = ratings["item_id"].map(item_map)
    return ratings, user_map, item_map


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — LIGHTGCN  (replaces SimpleGCN / SimpleGraphSAGE)
# ═══════════════════════════════════════════════════════════════════════════════

class LightGCN(nn.Module):
    """
    LightGCN — He et al. (2020).
    Pure neighborhood aggregation with no feature transformation or non-linearity.
    Final embedding = mean of layer-0 … layer-K embeddings.
    """
    def __init__(self, num_users: int, num_items: int, emb_dim: int = 64, num_layers: int = 3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_layers = num_layers
        # Learnable ID embeddings (no content features needed for LightGCN core)
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def forward(self, adj: torch.Tensor):
        """
        adj : symmetric, normalised adjacency of shape (N, N) where N = num_users + num_items.
        Returns final (N, emb_dim) embeddings (mean pooled across layers).
        """
        e0 = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        embs = [e0]
        e = e0
        for _ in range(self.num_layers):
            e = torch.sparse.mm(adj, e) if adj.is_sparse else adj @ e
            embs.append(e)
        out = torch.stack(embs, dim=1).mean(dim=1)  # (N, emb_dim)
        return out

    def bpr_loss(self, out: torch.Tensor, user_ids, pos_ids, neg_ids):
        """Bayesian Personalised Ranking loss (Rendle et al. 2009)."""
        u = out[user_ids]
        p = out[self.num_users + pos_ids]
        n = out[self.num_users + neg_ids]
        pos_scores = (u * p).sum(dim=1)
        neg_scores = (u * n).sum(dim=1)
        loss = -F.logsigmoid(pos_scores - neg_scores).mean()
        # L2 regularisation on initial embeddings only
        reg = (
            self.user_emb(user_ids).norm(2).pow(2) +
            self.item_emb(pos_ids).norm(2).pow(2) +
            self.item_emb(neg_ids).norm(2).pow(2)
        ) / len(user_ids)
        return loss + 1e-4 * reg


class SimpleGCN(nn.Module):
    """Classic GCN with linear layers (kept for comparison)."""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.convs = nn.ModuleList([nn.Linear(input_dim, hidden_dim)])
        for _ in range(num_layers - 2):
            self.convs.append(nn.Linear(hidden_dim, hidden_dim))
        self.convs.append(nn.Linear(hidden_dim, output_dim))
        self.dropout = dropout

    def forward(self, x, adj):
        h = x
        for i, layer in enumerate(self.convs):
            h = adj @ h
            h = layer(h)
            if i != len(self.convs) - 1:
                h = F.relu(F.dropout(h, p=self.dropout, training=self.training))
        return h


class SimpleGraphSAGE(nn.Module):
    """GraphSAGE with mean aggregation (kept for comparison)."""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(input_dim * 2, hidden_dim)])
        for _ in range(num_layers - 2):
            self.linears.append(nn.Linear(hidden_dim * 2, hidden_dim))
        self.linears.append(nn.Linear(hidden_dim * 2, output_dim))
        self.dropout = dropout

    def forward(self, x, adj):
        h = x
        for i, lin in enumerate(self.linears):
            deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
            neigh = (adj @ h) / deg
            h = lin(torch.cat([h, neigh], dim=1))
            if i != len(self.linears) - 1:
                h = F.relu(F.dropout(h, p=self.dropout, training=self.training))
        return h


class GATLayer(nn.Module):
    """
    Single Graph Attention Network layer (Veličković et al., 2018).
    Computes multi-head attention coefficients over the adjacency mask,
    then aggregates neighbour features weighted by those coefficients.

    Input  : (N, in_dim)
    Output : (N, out_dim * num_heads)  — heads are concatenated (or averaged on last layer)
    """
    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4,
                 dropout: float = 0.2, concat: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim   = out_dim
        self.concat    = concat
        self.dropout   = dropout

        # Shared linear projection for all heads
        self.W = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        # Attention vector: each head has a (2 * out_dim,) parameter
        self.a = nn.Parameter(torch.empty(num_heads, 2 * out_dim))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a.unsqueeze(0))

        self.leaky = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x   : (N, in_dim)  node features
        adj : (N, N)        binary/weighted adjacency (non-zero = edge exists)
        """
        N = x.size(0)
        # Project: (N, num_heads * out_dim) → (N, num_heads, out_dim)
        Wh = self.W(x).view(N, self.num_heads, self.out_dim)

        # Attention scores for every (i,j) pair — computed as
        # e_ij = LeakyReLU( a^T [Wh_i || Wh_j] )
        # To avoid O(N²) memory on large graphs we broadcast efficiently:
        Wh_src = Wh.unsqueeze(1).expand(N, N, self.num_heads, self.out_dim)  # (N,N,H,F)
        Wh_dst = Wh.unsqueeze(0).expand(N, N, self.num_heads, self.out_dim)  # (N,N,H,F)
        cat    = torch.cat([Wh_src, Wh_dst], dim=-1)                          # (N,N,H,2F)

        # a: (H, 2F) → broadcast over (N,N,H,2F)
        e = self.leaky((cat * self.a).sum(dim=-1))   # (N, N, H)

        # Mask out non-edges (set to -inf so softmax → 0)
        mask = (adj == 0).unsqueeze(-1).expand_as(e)
        e = e.masked_fill(mask, float("-inf"))

        alpha = F.softmax(e, dim=1)                  # (N, N, H)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # Aggregate: (N, N, H) × (N, H, F) → sum over neighbours → (N, H, F)
        # einsum: n = target, m = source, h = head, f = feature
        out = torch.einsum("nmh,mhf->nhf", alpha, Wh)   # (N, H, F)

        if self.concat:
            return F.elu(out.reshape(N, self.num_heads * self.out_dim))
        else:
            return out.mean(dim=1)   # (N, F)  — used on the final layer


class GAT(nn.Module):
    """
    Graph Attention Network for recommendation.
    Stacks multiple GATLayer blocks; the final layer averages heads to
    produce a fixed-size output embedding per node.

    Architecture:
        input_dim → [GATLayer × (num_layers-1), concat=True] → hidden_dim*heads
                  → [GATLayer × 1, concat=False]             → output_dim
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int = 2, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.layers = nn.ModuleList()
        self.dropout = dropout

        if num_layers == 1:
            # Single layer: directly map input → output (average heads)
            self.layers.append(
                GATLayer(input_dim, output_dim, num_heads=num_heads,
                         dropout=dropout, concat=False)
            )
        else:
            # First layer
            self.layers.append(
                GATLayer(input_dim, hidden_dim, num_heads=num_heads,
                         dropout=dropout, concat=True)
            )
            # Intermediate layers (if any)
            for _ in range(num_layers - 2):
                self.layers.append(
                    GATLayer(hidden_dim * num_heads, hidden_dim, num_heads=num_heads,
                             dropout=dropout, concat=True)
                )
            # Final layer: average heads → output_dim
            self.layers.append(
                GATLayer(hidden_dim * num_heads, output_dim, num_heads=num_heads,
                         dropout=dropout, concat=False)
            )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = layer(h, adj)
        return h


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — KNOWLEDGE GRAPH
# ═══════════════════════════════════════════════════════════════════════════════

def build_knowledge_graph(items_df: pd.DataFrame, ratings_df: pd.DataFrame) -> nx.DiGraph:
    """
    Build a heterogeneous knowledge graph with nodes:
      Movie, Genre, User
    and edges:
      (Movie)-[HAS_GENRE]->(Genre)
      (User) -[LIKED]   ->(Movie)   (rating >= 4)
    """
    G = nx.DiGraph()

    # Movie nodes
    for _, row in items_df.iterrows():
        G.add_node(f"movie_{row['item_id']}", type="movie", title=row["title"])

    # Genre nodes + edges
    for _, row in items_df.iterrows():
        genres = row.get("genres", [])
        if isinstance(genres, list):
            for g in genres:
                G.add_node(f"genre_{g}", type="genre", name=g)
                G.add_edge(f"movie_{row['item_id']}", f"genre_{g}", relation="HAS_GENRE")

    # User liked-movie edges (rating >= 4)
    liked = ratings_df[ratings_df["rating"] >= 4]
    for _, row in liked.iterrows():
        u_node = f"user_{int(row['user_id'])}"
        m_node = f"movie_{int(row['item_id'])}"
        if G.has_node(m_node):
            G.add_node(u_node, type="user")
            G.add_edge(u_node, m_node, relation="LIKED", rating=row["rating"])

    return G


def kg_explain(G: nx.DiGraph, user_id: int, item_id: int) -> str:
    """
    Return a one-sentence KG-based explanation for why item_id is recommended to user_id.
    Looks for shared genres between the target movie and movies the user liked.
    """
    u_node = f"user_{user_id}"
    m_node = f"movie_{item_id}"
    if not G.has_node(u_node) or not G.has_node(m_node):
        return "No knowledge-graph explanation available."

    # Genres of target movie
    target_genres = {v for _, v, d in G.out_edges(m_node, data=True) if d.get("relation") == "HAS_GENRE"}

    # Movies the user liked
    liked_movies = [v for _, v, d in G.out_edges(u_node, data=True) if d.get("relation") == "LIKED"]

    shared = set()
    for lm in liked_movies:
        lg = {v for _, v, d in G.out_edges(lm, data=True) if d.get("relation") == "HAS_GENRE"}
        shared |= target_genres & lg

    if shared:
        genre_list = ", ".join(g.replace("genre_", "") for g in shared)
        return f"Recommended because you liked movies in the **{genre_list}** genre(s)."
    return "Recommended based on your viewing history."


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — EMOTION / SENTIMENT ANALYSIS  (rule-based, no heavy models)
# ═══════════════════════════════════════════════════════════════════════════════

EMOTION_GENRE_MAP = {
    "happy":      ["Comedy", "Animation", "Musical", "Children"],
    "sad":        ["Drama", "Romance"],
    "excited":    ["Action", "Adventure", "Sci-Fi", "Thriller"],
    "scared":     ["Horror", "Thriller", "Mystery"],
    "thoughtful": ["Documentary", "Drama", "Film-Noir"],
    "relaxed":    ["Comedy", "Musical", "Romance", "Animation"],
    "angry":      ["Action", "Crime", "War"],
    "bored":      ["Adventure", "Fantasy", "Sci-Fi", "Animation"],
}

EMOTION_KEYWORDS = {
    "happy":      ["happy", "great", "wonderful", "cheerful", "joyful", "good mood", "elated"],
    "sad":        ["sad", "depressed", "unhappy", "miserable", "down", "melancholy", "crying"],
    "excited":    ["excited", "pumped", "thrilled", "hyped", "adrenaline", "energetic"],
    "scared":     ["scared", "afraid", "frightened", "nervous", "anxious", "terrified"],
    "thoughtful": ["thoughtful", "reflective", "curious", "philosophical", "pondering"],
    "relaxed":    ["relaxed", "calm", "chill", "peaceful", "easy-going", "laid back"],
    "angry":      ["angry", "frustrated", "annoyed", "mad", "furious", "irritated"],
    "bored":      ["bored", "boredom", "nothing to do", "dull", "tired of", "restless"],
}


def detect_emotion(text: str) -> str:
    """Simple keyword-based emotion detector. Returns detected emotion or 'neutral'."""
    text_lower = text.lower()
    scores = {emo: 0 for emo in EMOTION_KEYWORDS}
    for emo, kws in EMOTION_KEYWORDS.items():
        for kw in kws:
            if kw in text_lower:
                scores[emo] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "neutral"


def filter_by_emotion(items_df: pd.DataFrame, emotion: str) -> pd.DataFrame:
    """Return a subset of items matching the emotion-recommended genres."""
    preferred_genres = EMOTION_GENRE_MAP.get(emotion, [])
    if not preferred_genres:
        return items_df  # no filtering for neutral
    mask = items_df["genres"].apply(
        lambda gs: isinstance(gs, list) and any(g in preferred_genres for g in gs)
    )
    filtered = items_df[mask]
    return filtered if len(filtered) > 0 else items_df


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — MULTI-MODAL FEATURES  (text + numeric genre vector)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def compute_text_embeddings(texts, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def build_genre_vectors(items_df: pd.DataFrame) -> np.ndarray:
    """One-hot encode genres for each item → additional modality."""
    all_genres = sorted({g for gs in items_df["genres"] if isinstance(gs, list) for g in gs})
    genre_index = {g: i for i, g in enumerate(all_genres)}
    vecs = np.zeros((len(items_df), len(all_genres)), dtype=np.float32)
    for row_i, (_, row) in enumerate(items_df.iterrows()):
        for g in (row["genres"] if isinstance(row["genres"], list) else []):
            if g in genre_index:
                vecs[row_i, genre_index[g]] = 1.0
    return vecs, all_genres


@st.cache_data(show_spinner=False)
def build_features_and_adj(ratings_df, items_df, user_map, item_map,
                            emb_model="all-MiniLM-L6-v2",
                            use_multimodal=True):
    """
    Build node feature matrix and normalised adjacency.
    Multi-modal: concatenates sentence embeddings + genre one-hot vectors.
    """
    num_users = len(user_map)
    num_items = len(item_map)
    inv_item_map = {v: k for k, v in item_map.items()}

    ordered_items = items_df.set_index("item_id")
    texts = [ordered_items.loc[inv_item_map[i], "text"] for i in range(num_items)]
    items_ordered = [ordered_items.loc[inv_item_map[i]] for i in range(num_items)]

    text_embs = compute_text_embeddings(texts, model_name=emb_model)  # (M, 384)

    if use_multimodal:
        # Build genre vectors aligned with our item ordering
        genre_all = sorted({
            g for row in items_ordered
            for g in (row["genres"] if isinstance(row.get("genres"), list) else [])
        })
        genre_idx = {g: i for i, g in enumerate(genre_all)}
        genre_vecs = np.zeros((num_items, len(genre_all)), dtype=np.float32)
        for i, row in enumerate(items_ordered):
            for g in (row.get("genres") or []):
                if g in genre_idx:
                    genre_vecs[i, genre_idx[g]] = 1.0
        movie_feats = np.hstack([text_embs, genre_vecs])  # (M, 384 + G)
    else:
        movie_feats = text_embs

    fdim = movie_feats.shape[1]
    user_feats = np.zeros((num_users, fdim), dtype=np.float32)
    for u in range(num_users):
        rated = ratings_df[ratings_df["user_idx"] == u]["item_idx"].values
        if len(rated) > 0:
            user_feats[u] = movie_feats[rated].mean(axis=0)

    features = torch.tensor(np.vstack([user_feats, movie_feats]), dtype=torch.float32)

    # Normalised adjacency (symmetric, with self-loops)
    N = num_users + num_items
    adj = torch.zeros((N, N), dtype=torch.float32)
    for _, row in ratings_df.iterrows():
        u, v = int(row["user_idx"]), int(row["item_idx"])
        adj[u, num_users + v] = 1.0
        adj[num_users + v, u] = 1.0
    adj += torch.eye(N)
    deg = adj.sum(dim=1)
    d_inv_sqrt = torch.pow(deg.clamp(min=1e-12), -0.5)
    adj_norm = d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)

    return features, adj_norm, num_users, num_items, text_embs


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — TRAINING  (BPR for LightGCN; BCE for GCN/SAGE)
# ═══════════════════════════════════════════════════════════════════════════════

def sample_negatives(ratings_df, num_users, num_items, n):
    positives = set(zip(ratings_df["user_idx"].astype(int), ratings_df["item_idx"].astype(int)))
    negs = set()
    while len(negs) < n:
        u, v = random.randrange(num_users), random.randrange(num_items)
        if (u, v) not in positives:
            negs.add((u, v))
    return list(negs)


def train_lightgcn(model: LightGCN, adj_norm, ratings_df, num_users, num_items,
                   epochs=20, lr=1e-3, device="cpu"):
    model.to(device)
    adj_norm = adj_norm.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    pos_pairs = list(zip(ratings_df["user_idx"].astype(int), ratings_df["item_idx"].astype(int)))
    prog = st.progress(0)
    loss_history = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(adj_norm)
        # Sample negatives for BPR
        sample = random.sample(pos_pairs, min(len(pos_pairs), 2048))
        u_ids = torch.tensor([p[0] for p in sample], device=device)
        p_ids = torch.tensor([p[1] for p in sample], device=device)
        neg = sample_negatives(ratings_df, num_users, num_items, len(sample))
        n_ids = torch.tensor([p[1] for p in neg], device=device)
        loss = model.bpr_loss(out, u_ids, p_ids, n_ids)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss))
        prog.progress((epoch + 1) / epochs)
    prog.empty()
    return model, loss_history


def train_classic(model, features, adj_norm, ratings_df, num_users, num_items,
                  epochs=10, lr=1e-3, device="cpu"):
    model.to(device)
    features = features.to(device)
    adj_norm = adj_norm.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    pos_pairs = [(int(r["user_idx"]), int(r["item_idx"])) for _, r in ratings_df.iterrows()]
    neg_pairs = sample_negatives(ratings_df, num_users, num_items, len(pos_pairs))
    pairs = pos_pairs + neg_pairs
    labels = torch.tensor([1.0] * len(pos_pairs) + [0.0] * len(neg_pairs),
                          dtype=torch.float32, device=device)
    prog = st.progress(0)
    loss_history = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(features, adj_norm)
        scores = torch.stack([(out[u] * out[num_users + v]).sum() for u, v in pairs])
        loss = bce(scores, labels)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss))
        prog.progress((epoch + 1) / epochs)
    prog.empty()
    return model, loss_history


def prepare_splits(ratings_df, test_size=0.2):
    return train_test_split(ratings_df, test_size=test_size, random_state=42)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — ENHANCED EVALUATION METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def precision_at_k(rec_list, ground_truth, k):
    top_k = rec_list[:k]
    return sum(1 for i in top_k if i in ground_truth) / k


def recall_at_k(rec_list, ground_truth, k):
    if not ground_truth:
        return 0.0
    top_k = rec_list[:k]
    return sum(1 for i in top_k if i in ground_truth) / len(ground_truth)


def hit_rate_at_k(rec_list, ground_truth, k):
    return 1.0 if any(i in ground_truth for i in rec_list[:k]) else 0.0


def ndcg_at_k(rec_list, ground_truth, k):
    """Normalised Discounted Cumulative Gain @ K."""
    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, item in enumerate(rec_list[:k])
        if item in ground_truth
    )
    ideal = sum(1.0 / np.log2(rank + 2) for rank in range(min(k, len(ground_truth))))
    return dcg / ideal if ideal > 0 else 0.0


def mrr(rec_list, ground_truth):
    """Mean Reciprocal Rank."""
    for rank, item in enumerate(rec_list):
        if item in ground_truth:
            return 1.0 / (rank + 1)
    return 0.0


def catalog_coverage(all_ranked_lists, num_items):
    """Fraction of catalogue recommended at least once."""
    seen = set()
    for rl in all_ranked_lists:
        seen.update(rl)
    return len(seen) / num_items


def intra_list_diversity(rec_list, text_embs, k=10):
    """Average pairwise cosine distance within the top-K list (higher = more diverse)."""
    idxs = rec_list[:k]
    if len(idxs) < 2:
        return 0.0
    vecs = text_embs[idxs]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)
    vecs_n = vecs / norms
    sim_mat = vecs_n @ vecs_n.T
    n = len(idxs)
    total = (sim_mat.sum() - np.trace(sim_mat)) / (n * (n - 1))
    return float(1.0 - total)


def evaluate_model(model, features, adj_norm, ratings_df, test_df, num_users, num_items,
                   model_type, text_embs, ks=(5, 10, 20), hybrid_alpha=0.6,
                   sample_n=50, device="cpu"):
    sample_users = random.sample(range(num_users), min(sample_n, num_users))
    results = {k: {"hr": [], "prec": [], "recall": [], "ndcg": [], "mrr": []} for k in ks}
    all_ranked = []
    diversity_scores = []

    for u in tqdm(sample_users, desc="Evaluating"):
        gt = test_df[test_df["user_idx"] == u]["item_idx"].tolist()
        if not gt:
            continue
        ranked, *_ = recommend_for_user(
            u, model, features, adj_norm, num_users, num_items,
            top_k=max(ks), hybrid_alpha=hybrid_alpha, text_embs=text_embs,
            model_type=model_type, device=device,
        )
        all_ranked.append(ranked.tolist())
        diversity_scores.append(intra_list_diversity(ranked.tolist(), text_embs, k=10))
        for k in ks:
            results[k]["hr"].append(hit_rate_at_k(ranked, gt, k))
            results[k]["prec"].append(precision_at_k(ranked, gt, k))
            results[k]["recall"].append(recall_at_k(ranked, gt, k))
            results[k]["ndcg"].append(ndcg_at_k(ranked, gt, k))
            results[k]["mrr"].append(mrr(ranked, gt))

    summary = {}
    for k in ks:
        summary[k] = {m: float(np.mean(v)) for m, v in results[k].items()}
    summary["coverage"] = catalog_coverage(all_ranked, num_items)
    summary["diversity"] = float(np.mean(diversity_scores)) if diversity_scores else 0.0
    return summary


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — SCORING & RECOMMENDATION
# ═══════════════════════════════════════════════════════════════════════════════

def minmax_norm(arr):
    lo, hi = arr.min(), arr.max()
    return np.zeros_like(arr, dtype=np.float32) if hi == lo else (arr - lo) / (hi - lo + 1e-12)


def recommend_for_user(user_idx, model, features, adj_norm, num_users, num_items,
                       top_k=10, hybrid_alpha=0.6, text_embs=None,
                       model_type="LightGCN", device="cpu"):
    model.eval()
    with torch.no_grad():
        if model_type == "LightGCN":
            out = model(adj_norm.to(device)).cpu().numpy()
        else:
            out = model(features.to(device), adj_norm.to(device)).cpu().numpy()

    user_vec = out[user_idx]
    item_vecs = out[num_users: num_users + num_items]
    gnn_raw = (item_vecs @ user_vec)

    if text_embs is not None:
        u_t = text_embs[user_idx] if user_idx < len(text_embs) else text_embs.mean(0)
        norms = np.linalg.norm(text_embs, axis=1).clip(min=1e-12)
        llm_raw = (text_embs / norms[:, None]) @ (u_t / (np.linalg.norm(u_t) + 1e-12))
    else:
        llm_raw = np.zeros(num_items, dtype=np.float32)

    gnn_n = minmax_norm(gnn_raw)
    llm_n = minmax_norm(llm_raw)
    hybrid = hybrid_alpha * gnn_n + (1.0 - hybrid_alpha) * llm_n
    ranked = np.argsort(-hybrid)
    return ranked, gnn_raw, llm_raw, gnn_n, llm_n, hybrid


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — EXPLAINABLE AI  (XAI)
# ═══════════════════════════════════════════════════════════════════════════════

def explain_recommendation(user_idx, item_idx, gnn_n, llm_n, hybrid,
                            text_embs, items_df, inv_item_map,
                            kg: nx.DiGraph, user_id: int,
                            ratings_df, item_map):
    """
    Return a structured dict with multi-faceted XAI explanation:
    - score breakdown
    - top similar movies from user history
    - KG-path explanation
    """
    item_original_id = inv_item_map[item_idx]
    item_row = items_df[items_df["item_id"] == item_original_id]
    title = item_row["title"].values[0] if len(item_row) > 0 else "Unknown"
    genres = item_row["genres"].values[0] if len(item_row) > 0 else []

    # Similar movies from user history
    user_rated = ratings_df[ratings_df["user_idx"] == user_idx]["item_idx"].values[:5]
    similar_titles = []
    if text_embs is not None and len(user_rated) > 0:
        target_emb = text_embs[item_idx]
        sims = cosine_similarity(target_emb.reshape(1, -1), text_embs[user_rated])[0]
        best_idxs = np.argsort(-sims)[:3]
        for bi in best_idxs:
            ri = user_rated[bi]
            oid = inv_item_map.get(ri)
            if oid:
                row = items_df[items_df["item_id"] == oid]
                if len(row) > 0:
                    similar_titles.append(
                        (row["title"].values[0], float(sims[bi]))
                    )

    kg_reason = kg_explain(kg, user_id, item_original_id)

    return {
        "title": title,
        "genres": genres,
        "gnn_score": float(gnn_n[item_idx]),
        "llm_score": float(llm_n[item_idx]),
        "hybrid_score": float(hybrid[item_idx]),
        "similar_from_history": similar_titles,
        "kg_explanation": kg_reason,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — RL-BASED ADAPTATION  (simple bandit feedback loop)
# ═══════════════════════════════════════════════════════════════════════════════

class BanditAdaptor:
    """
    A simple Upper-Confidence-Bound (UCB1) bandit that adjusts the hybrid alpha
    (GNN vs LLM weight) based on user click feedback.
    The arms are discrete alpha values: [0.1, 0.3, 0.5, 0.7, 0.9].
    """
    ARMS = [0.1, 0.3, 0.5, 0.7, 0.9]

    def __init__(self):
        self.counts = {a: 0 for a in self.ARMS}
        self.rewards = {a: 0.0 for a in self.ARMS}
        self.total = 0

    def select_arm(self) -> float:
        for a in self.ARMS:
            if self.counts[a] == 0:
                return a
        ucb = {
            a: self.rewards[a] / self.counts[a] +
               np.sqrt(2 * np.log(self.total) / self.counts[a])
            for a in self.ARMS
        }
        return max(ucb, key=ucb.get)

    def update(self, arm: float, reward: float):
        self.counts[arm] += 1
        self.rewards[arm] += reward
        self.total += 1

    def best_alpha(self) -> float:
        tried = {a for a in self.ARMS if self.counts[a] > 0}
        if not tried:
            return 0.6
        return max(tried, key=lambda a: self.rewards[a] / max(self.counts[a], 1))


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — CONVERSATIONAL CHATBOT  (rule-based + recommendation integration)
# ═══════════════════════════════════════════════════════════════════════════════

CHATBOT_INTENTS = {
    "greet":     ["hello", "hi", "hey", "good morning", "good evening"],
    "bye":       ["bye", "goodbye", "see you", "quit", "exit"],
    "recommend": ["recommend", "suggest", "what should i watch", "movie for", "show me"],
    "mood":      ["feel", "feeling", "mood", "emotion", "happy", "sad", "bored", "excited"],
    "explain":   ["why", "explain", "reason", "because", "how come"],
    "help":      ["help", "what can you do", "commands", "options"],
}

RESPONSES = {
    "greet":  "Hello! 🎬 I'm your movie recommendation assistant. Tell me how you're feeling or ask me to recommend something!",
    "bye":    "Goodbye! Enjoy your movie! 🍿",
    "help":   (
        "I can:\n"
        "- **Recommend movies** based on your emotion ('I feel excited')\n"
        "- **Explain** why a movie was recommended ('Why this movie?')\n"
        "- **Show top picks** for you\n"
        "Just type naturally!"
    ),
}


def chatbot_respond(user_msg: str, user_idx: int,
                    model, features, adj_norm, num_users, num_items,
                    items_df, inv_item_map, item_map, ratings_df,
                    kg, text_embs, model_type="LightGCN", device="cpu") -> str:
    """
    Rule-based chatbot that detects intent and returns appropriate response,
    including emotion-aware movie recommendations.
    """
    msg = user_msg.lower().strip()

    # Detect intent
    intent = None
    for intent_name, kws in CHATBOT_INTENTS.items():
        if any(kw in msg for kw in kws):
            intent = intent_name
            break

    if intent in ("greet", "bye", "help"):
        return RESPONSES[intent]

    # Emotion / mood-based recommendation
    emotion = detect_emotion(msg)
    if intent in ("mood", "recommend") or emotion != "neutral":
        emotion_label = emotion if emotion != "neutral" else "your taste"
        filtered = filter_by_emotion(items_df, emotion)
        filtered_ids = set(filtered["item_id"].tolist())

        ranked, gnn_raw, llm_raw, gnn_n, llm_n, hybrid = recommend_for_user(
            user_idx, model, features, adj_norm, num_users, num_items,
            top_k=20, hybrid_alpha=0.6, text_embs=text_embs,
            model_type=model_type, device=device,
        )

        # Filter ranked list to emotion-compatible items
        inv_im = inv_item_map
        filtered_ranked = [
            i for i in ranked
            if inv_im.get(i) in filtered_ids
        ][:5] or ranked[:5].tolist()

        reply = f"You seem **{emotion_label}**. Here are movies for your mood:\n\n"
        for rank_i, item_i in enumerate(filtered_ranked, 1):
            oid = inv_im.get(int(item_i))
            if oid is None:
                continue
            row = items_df[items_df["item_id"] == oid]
            t = row["title"].values[0] if len(row) > 0 else "?"
            score = float(hybrid[item_i])
            reply += f"{rank_i}. **{t}** (score: {score:.3f})\n"
        return reply

    if intent == "explain":
        return (
            "To see an explanation, click **Show XAI Explanation** "
            "next to any recommended movie in the Recommendations tab."
        )

    # Fallback
    return (
        "I'm not sure I understood that. Try:\n"
        "- 'I feel happy, recommend something'\n"
        "- 'Suggest an action movie'\n"
        "- 'Why was this recommended?'"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# STREAMLIT APP
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Hybrid Movie Recommendation System Using GNN and LLM",
    page_icon="🎬",
    layout="wide",
)
st.title("🎬 Hybrid Movie Recommendation System Using GNN and LLM")

# ── Session state initialisation ─────────────────────────────────────────────
defaults = {
    "model": None,
    "model_type": "LightGCN",
    "features": None,
    "adj_norm": None,
    "num_users": 0,
    "num_items": 0,
    "text_embs": None,
    "ratings_filtered": None,
    "test_df": None,
    "items_df": None,
    "inv_item_map": None,
    "item_map": None,
    "user_map": None,
    "kg": None,
    "bandit": BanditAdaptor(),
    "chat_history": [],
    "loss_history": [],
    "dataset_name": "MovieLens 100K (~5 MB)",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Configuration")

    # ── Dataset ──────────────────────────────────────────────────────────────
    st.subheader("1️⃣  Dataset")
    dataset_choice = st.selectbox("Choose dataset", list(DATASET_CONFIGS.keys()))
    if st.button("Download & Load Dataset", use_container_width=True):
        with st.spinner("Downloading …"):
            download_dataset(dataset_choice)
        ratings_raw, items_df_raw = load_dataset(dataset_choice)
        st.session_state["dataset_name"] = dataset_choice
        st.success(f"Loaded {len(ratings_raw):,} ratings for {ratings_raw['item_id'].nunique():,} movies.")

    # ── Graph Filters ─────────────────────────────────────────────────────────
    st.subheader("2️⃣  Graph Filters")
    min_ratings  = st.slider("Min ratings per user", 1, 20, 5)
    max_users    = st.slider("Max users",  50, 2000, 500)
    max_items    = st.slider("Max movies", 50, 2000, 1000)
    multimodal   = st.checkbox("Multi-modal features (text + genre vectors)", value=True)

    # ── Model ────────────────────────────────────────────────────────────────
    st.subheader("3️⃣  Model")
    model_type = st.selectbox("GNN Architecture", ["LightGCN", "GAT", "GCN", "GraphSAGE"])
    emb_dim    = st.slider("Embedding dimension", 16, 256, 64)
    num_layers = st.slider("GNN layers", 1, 5, 3)
    num_heads  = st.slider("Attention heads (GAT only)", 1, 8, 4)
    epochs     = st.slider("Training epochs", 1, 100, 20)
    lr         = st.select_slider("Learning rate", [1e-4, 5e-4, 1e-3, 5e-3], value=1e-3)
    hybrid_alpha = st.slider("Hybrid α (GNN weight)", 0.0, 1.0, 0.6, step=0.05)

    # ── Build + Train ─────────────────────────────────────────────────────────
    st.subheader("4️⃣  Build & Train")
    if st.button("🔧 Build Graph & Features", use_container_width=True):
        ratings_raw, items_df_raw = load_dataset(dataset_choice)
        rf, um, im = build_interaction_graph(
            ratings_raw, min_ratings=min_ratings,
            max_users=max_users, max_items=max_items,
        )
        with st.spinner("Computing embeddings …"):
            feats, adj, nu, ni, t_embs = build_features_and_adj(
                rf, items_df_raw, um, im, use_multimodal=multimodal,
            )
        train_df, test_df = prepare_splits(rf)
        inv_im = {v: k for k, v in im.items()}

        # Filter items_df to those in our item_map
        items_in_graph = items_df_raw[items_df_raw["item_id"].isin(im.keys())].copy()

        with st.spinner("Building Knowledge Graph …"):
            kg = build_knowledge_graph(items_in_graph, rf)

        st.session_state.update({
            "ratings_filtered": rf,
            "test_df": test_df,
            "items_df": items_in_graph,
            "user_map": um,
            "item_map": im,
            "inv_item_map": inv_im,
            "features": feats,
            "adj_norm": adj,
            "num_users": nu,
            "num_items": ni,
            "text_embs": t_embs,
            "kg": kg,
            "model_type": model_type,
            "model": None,
        })
        st.success(f"Graph ready: {nu} users, {ni} movies, {kg.number_of_edges()} KG edges.")

    if st.button("🚀 Train Model", use_container_width=True):
        nu = st.session_state["num_users"]
        ni = st.session_state["num_items"]
        if nu == 0:
            st.warning("Build graph first.")
        else:
            feats = st.session_state["features"]
            adj   = st.session_state["adj_norm"]
            rf    = st.session_state["ratings_filtered"]
            with st.spinner("Training …"):
                if model_type == "LightGCN":
                    m = LightGCN(nu, ni, emb_dim=emb_dim, num_layers=num_layers)
                    m, lh = train_lightgcn(m, adj, rf, nu, ni, epochs=epochs, lr=lr)
                elif model_type == "GAT":
                    m = GAT(feats.shape[1], emb_dim * 2, emb_dim,
                            num_layers=num_layers, num_heads=num_heads)
                    m, lh = train_classic(m, feats, adj, rf, nu, ni, epochs=epochs, lr=lr)
                elif model_type == "GCN":
                    m = SimpleGCN(feats.shape[1], emb_dim * 2, emb_dim, num_layers)
                    m, lh = train_classic(m, feats, adj, rf, nu, ni, epochs=epochs, lr=lr)
                else:
                    m = SimpleGraphSAGE(feats.shape[1], emb_dim * 2, emb_dim, num_layers)
                    m, lh = train_classic(m, feats, adj, rf, nu, ni, epochs=epochs, lr=lr)
            st.session_state["model"] = m
            st.session_state["model_type"] = model_type
            st.session_state["loss_history"] = lh
            st.success("Training complete! ✅")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_rec, tab_eval, tab_kg, tab_chat, tab_rl = st.tabs(
    ["🎯 Recommendations", "📊 Evaluation", "🕸️ Knowledge Graph",
     "💬 Chatbot", "🤖 RL Adaptation"]
)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — RECOMMENDATIONS  (with XAI + Emotion filter)
# ─────────────────────────────────────────────────────────────────────────────
with tab_rec:
    st.header("🎯 Personalised Recommendations")
    if st.session_state["model"] is None:
        st.info("Train a model using the sidebar to get recommendations.")
    else:
        col1, col2 = st.columns([2, 1])
        with col1:
            user_idx = st.number_input(
                "User index", 0, max(0, st.session_state["num_users"] - 1), 0
            )
            K = st.slider("Top-K recommendations", 1, 50, 10)
        with col2:
            emotion_input = st.text_input(
                "How are you feeling? (optional)", placeholder="e.g. excited, sad …"
            )
            show_xai = st.checkbox("Show XAI Explanation", value=True)

        if st.button("🎬 Get Recommendations"):
            state = st.session_state
            emotion = detect_emotion(emotion_input) if emotion_input else "neutral"

            ranked, gnn_raw, llm_raw, gnn_n, llm_n, hybrid = recommend_for_user(
                int(user_idx), state["model"], state["features"], state["adj_norm"],
                state["num_users"], state["num_items"],
                top_k=K, hybrid_alpha=hybrid_alpha,
                text_embs=state["text_embs"],
                model_type=state["model_type"],
            )

            # Emotion filter
            if emotion != "neutral":
                st.info(f"Detected emotion: **{emotion}** — filtering recommendations.")
                filtered_ids = set(
                    filter_by_emotion(state["items_df"], emotion)["item_id"].tolist()
                )
                ranked_filtered = [
                    i for i in ranked
                    if state["inv_item_map"].get(int(i)) in filtered_ids
                ][:K] or ranked[:K].tolist()
            else:
                ranked_filtered = ranked[:K].tolist()

            st.subheader(f"Top-{K} recommendations for User {user_idx}")
            for rank_pos, item_i in enumerate(ranked_filtered, 1):
                item_i = int(item_i)
                oid = state["inv_item_map"].get(item_i)
                if oid is None:
                    continue
                row = state["items_df"][state["items_df"]["item_id"] == oid]
                title = row["title"].values[0] if len(row) > 0 else "?"
                genres = row["genres"].values[0] if len(row) > 0 else []
                genre_str = ", ".join(genres) if isinstance(genres, list) else ""

                with st.expander(f"**{rank_pos}. {title}** — {genre_str}"):
                    c1, c2, c3 = st.columns(3)
                    c1.metric("GNN Score",    f"{gnn_n[item_i]:.4f}")
                    c2.metric("LLM Score",    f"{llm_n[item_i]:.4f}")
                    c3.metric("Hybrid Score", f"{hybrid[item_i]:.4f}")

                    if show_xai and state["kg"] is not None:
                        xai = explain_recommendation(
                            int(user_idx), item_i,
                            gnn_n, llm_n, hybrid,
                            state["text_embs"],
                            state["items_df"],
                            state["inv_item_map"],
                            state["kg"],
                            list(state["user_map"].keys())[int(user_idx)]
                            if int(user_idx) < len(state["user_map"]) else 0,
                            state["ratings_filtered"],
                            state["item_map"],
                        )
                        st.markdown("**🔍 XAI Explanation**")
                        st.write(xai["kg_explanation"])
                        if xai["similar_from_history"]:
                            st.write("*Similar to movies you liked:*")
                            for t, s in xai["similar_from_history"]:
                                st.write(f"  • {t} (similarity: {s:.3f})")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
with tab_eval:
    st.header("📊 Model Evaluation")
    if st.session_state["model"] is None:
        st.info("Train a model first.")
    else:
        sample_n = st.slider("Users to sample", 10, 200, 50)
        if st.button("▶️ Run Evaluation"):
            state = st.session_state
            with st.spinner("Evaluating …"):
                summary = evaluate_model(
                    state["model"], state["features"], state["adj_norm"],
                    state["ratings_filtered"], state["test_df"],
                    state["num_users"], state["num_items"],
                    model_type=state["model_type"],
                    text_embs=state["text_embs"],
                    ks=(5, 10, 20),
                    hybrid_alpha=hybrid_alpha,
                    sample_n=sample_n,
                )

            # Display results table
            rows = []
            for k in (5, 10, 20):
                m = summary[k]
                rows.append({
                    "K": k,
                    "Hit Rate": f"{m['hr']:.4f}",
                    "Precision": f"{m['prec']:.4f}",
                    "Recall":    f"{m['recall']:.4f}",
                    "NDCG":      f"{m['ndcg']:.4f}",
                    "MRR":       f"{m['mrr']:.4f}",
                })
            st.dataframe(pd.DataFrame(rows).set_index("K"), use_container_width=True)

            col1, col2 = st.columns(2)
            col1.metric("Catalogue Coverage", f"{summary['coverage']:.2%}")
            col2.metric("Intra-list Diversity", f"{summary['diversity']:.4f}")

        # Training loss curve
        if st.session_state["loss_history"]:
            st.subheader("Training Loss")
            st.line_chart(
                pd.DataFrame({"Loss": st.session_state["loss_history"]})
            )

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — KNOWLEDGE GRAPH
# ─────────────────────────────────────────────────────────────────────────────
with tab_kg:
    st.header("🕸️ Knowledge Graph Explorer")
    if st.session_state["kg"] is None:
        st.info("Build the graph first (sidebar → Build Graph & Features).")
    else:
        kg = st.session_state["kg"]
        st.metric("KG Nodes", kg.number_of_nodes())
        st.metric("KG Edges", kg.number_of_edges())

        node_types = {d["type"] for _, d in kg.nodes(data=True)}
        st.write(f"Node types: {', '.join(node_types)}")

        # Genre statistics
        st.subheader("Top Genres by Movie Count")
        genre_nodes = [n for n, d in kg.nodes(data=True) if d.get("type") == "genre"]
        genre_counts = {
            g.replace("genre_", ""): sum(
                1 for _, tgt in kg.in_edges(g)
            )
            for g in genre_nodes
        }
        genre_df = (
            pd.DataFrame.from_dict(genre_counts, orient="index", columns=["count"])
            .sort_values("count", ascending=False)
            .head(15)
        )
        st.bar_chart(genre_df)

        # KG path explanation for a user-item pair
        st.subheader("Path Explanation")
        col1, col2 = st.columns(2)
        with col1:
            kg_user_idx = st.number_input("User index", 0,
                                          max(0, st.session_state["num_users"] - 1), 0,
                                          key="kg_user")
        with col2:
            kg_item_idx = st.number_input("Item index", 0,
                                          max(0, st.session_state["num_items"] - 1), 0,
                                          key="kg_item")
        if st.button("Explain via KG"):
            state = st.session_state
            um = state["user_map"]
            inv_um = {v: k for k, v in um.items()}
            original_user_id = inv_um.get(int(kg_user_idx), 0)
            original_item_id = state["inv_item_map"].get(int(kg_item_idx))
            if original_item_id:
                explanation = kg_explain(kg, original_user_id, original_item_id)
                st.success(explanation)
            else:
                st.warning("Item not found in graph.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — CONVERSATIONAL CHATBOT
# ─────────────────────────────────────────────────────────────────────────────
with tab_chat:
    st.header("💬 Movie Recommendation Chatbot")

    # Display history
    for role, msg in st.session_state["chat_history"]:
        with st.chat_message(role):
            st.markdown(msg)

    user_input = st.chat_input("Ask me anything about movies …")
    if user_input:
        st.session_state["chat_history"].append(("user", user_input))
        with st.chat_message("user"):
            st.markdown(user_input)

        state = st.session_state
        if state["model"] is not None:
            # Extract user idx from message if present, else default to 0
            match = re.search(r"user\s+(\d+)", user_input.lower())
            chat_user_idx = int(match.group(1)) if match else 0
            chat_user_idx = min(chat_user_idx, max(0, state["num_users"] - 1))

            reply = chatbot_respond(
                user_input, chat_user_idx,
                state["model"], state["features"], state["adj_norm"],
                state["num_users"], state["num_items"],
                state["items_df"], state["inv_item_map"],
                state["item_map"], state["ratings_filtered"],
                state["kg"], state["text_embs"],
                model_type=state["model_type"],
            )
        else:
            emotion = detect_emotion(user_input)
            if emotion != "neutral":
                reply = (
                    f"I detected you're feeling **{emotion}**! "
                    "Train a model first so I can give you personalised recommendations. "
                    f"In the meantime, for **{emotion}** moods I suggest: "
                    + ", ".join(EMOTION_GENRE_MAP.get(emotion, ["Drama"]))
                    + " movies."
                )
            else:
                reply = "Please train a model first, then I can give you personalised suggestions!"

        st.session_state["chat_history"].append(("assistant", reply))
        with st.chat_message("assistant"):
            st.markdown(reply)

    if st.button("🗑️ Clear Chat"):
        st.session_state["chat_history"] = []
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — RL ADAPTATION
# ─────────────────────────────────────────────────────────────────────────────
with tab_rl:
    st.header("🤖 RL-based Hybrid α Adaptation (UCB1 Bandit)")
    st.markdown(
        """
        The system uses a **UCB1 bandit** to learn the best hybrid weight α
        (GNN vs LLM) from your feedback.

        - Click **👍 Good** if the recommendations felt relevant.
        - Click **👎 Poor** if they did not.
        - The bandit will progressively favour the α that generates
          the most positive signals.
        """
    )

    bandit: BanditAdaptor = st.session_state["bandit"]
    current_arm = bandit.select_arm()
    st.info(f"Current α selected by bandit: **{current_arm}**")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("👍 Good recommendations"):
            bandit.update(current_arm, 1.0)
            st.success(f"Reward +1 recorded for α={current_arm}")
    with col2:
        if st.button("👎 Poor recommendations"):
            bandit.update(current_arm, 0.0)
            st.warning(f"Reward 0 recorded for α={current_arm}")

    st.subheader("Bandit Statistics")
    rows = []
    for arm in bandit.ARMS:
        c = bandit.counts[arm]
        r = bandit.rewards[arm]
        rows.append({
            "α": arm,
            "Trials": c,
            "Total Reward": r,
            "Avg Reward": f"{r/c:.3f}" if c > 0 else "—",
        })
    st.dataframe(pd.DataFrame(rows).set_index("α"), use_container_width=True)

    best = bandit.best_alpha()
    st.success(f"**Best α so far: {best}** — use this in the Recommendations tab for optimal results.")

    if st.button("🔄 Reset Bandit"):
        st.session_state["bandit"] = BanditAdaptor()
        st.rerun()
