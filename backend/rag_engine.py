"""
FAISS + Sentence-Transformers RAG Engine
Stores all 150+ interview questions as embeddings.
Retrieves semantically similar questions for adaptive assessment.
"""
import numpy as np
import faiss
import json
import os
import pickle
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer

# ── Full question bank ────────────────────────────────────────────────────
QUESTION_BANK = {
    "python": {
        "beginner": [
            {"type": "conceptual", "q": "What is the difference between a list and a tuple? When would you use each?"},
            {"type": "practical", "q": "Walk me through how you'd reverse a string in Python — what's your approach?"},
            {"type": "scenario", "q": "You're getting a KeyError when accessing a dictionary. How do you debug and fix it?"},
            {"type": "conceptual", "q": "What are Python decorators? Can you show a simple example?"},
        ],
        "junior": [
            {"type": "conceptual", "q": "Explain Python's GIL — what is it and how does it affect multithreading?"},
            {"type": "practical", "q": "How would you use a generator to process a 10GB log file without loading it into memory?"},
            {"type": "scenario", "q": "Your Python app is leaking memory over time. How would you diagnose and fix it?"},
            {"type": "conceptual", "q": "What is the difference between @staticmethod and @classmethod? Give a real use case for each."},
            {"type": "practical", "q": "Explain list comprehensions vs generator expressions — when do you pick each?"},
        ],
        "mid": [
            {"type": "conceptual", "q": "Explain Python's async/await and the event loop. How does it differ from threading?"},
            {"type": "practical", "q": "Design a retry decorator with exponential backoff. Walk me through the implementation."},
            {"type": "scenario", "q": "You need to make 1 million API calls as fast as possible in Python. What's your strategy?"},
            {"type": "conceptual", "q": "What are metaclasses and when would you actually use one in production?"},
            {"type": "design", "q": "How do you structure a large Python project for maintainability and testability?"},
        ],
        "senior": [
            {"type": "design", "q": "Design a plugin architecture in Python using ABCs. What are the trade-offs?"},
            {"type": "scenario", "q": "You're taking over a 500k-line Python codebase with no tests. What's your 90-day plan?"},
            {"type": "conceptual", "q": "Explain CPython's memory model — reference counting, cyclic GC, pymalloc arenas."},
            {"type": "design", "q": "How would you build a distributed task queue in Python from scratch?"},
        ],
    },
    "javascript": {
        "beginner": [
            {"type": "conceptual", "q": "What is the difference between var, let, and const? Why does it matter in practice?"},
            {"type": "practical", "q": "How do you handle async operations in JavaScript? Walk me through callbacks vs Promises."},
            {"type": "scenario", "q": "Your function is returning undefined instead of a value. What are the likely causes?"},
        ],
        "junior": [
            {"type": "conceptual", "q": "Explain the JavaScript event loop — call stack, microtask queue, and macrotask queue."},
            {"type": "practical", "q": "Implement debounce from scratch. When would you use it instead of throttle?"},
            {"type": "scenario", "q": "Users report the page freezes for 2 seconds on a button click. How do you diagnose this?"},
            {"type": "conceptual", "q": "What are closures? Give me a real-world example where you've used them."},
        ],
        "mid": [
            {"type": "conceptual", "q": "Explain microtasks vs macrotasks. How does this affect Promise chaining performance?"},
            {"type": "practical", "q": "How would you implement client-side rate limiting for API calls?"},
            {"type": "scenario", "q": "Your React SPA bundle is 4MB and slow on mobile. What's your optimization strategy?"},
        ],
        "senior": [
            {"type": "design", "q": "Design a reactive state management system from scratch — no Redux, no Zustand. Walk me through it."},
            {"type": "conceptual", "q": "How does V8's JIT compiler work and how do you write JS that benefits from it?"},
            {"type": "scenario", "q": "Architect a real-time collaborative document editor. What are the key technical challenges?"},
        ],
    },
    "react": {
        "beginner": [
            {"type": "conceptual", "q": "What is the virtual DOM? How does React use it to improve performance?"},
            {"type": "practical", "q": "Explain useState and useEffect. When exactly does useEffect run?"},
            {"type": "scenario", "q": "Your component re-renders on every keystroke even for unrelated state. Why and how do you fix it?"},
        ],
        "junior": [
            {"type": "conceptual", "q": "Explain React's reconciliation algorithm — how does it decide what to re-render?"},
            {"type": "practical", "q": "When would you use useCallback vs useMemo? What exactly are they memoizing?"},
            {"type": "scenario", "q": "A deeply nested component needs data from the root. How do you handle this without prop drilling?"},
        ],
        "mid": [
            {"type": "practical", "q": "How would you virtualize a list of 100k items in React? Walk through your approach."},
            {"type": "design", "q": "When would you choose Redux vs Zustand vs Context + useReducer? What drives the decision?"},
            {"type": "conceptual", "q": "What is React Fiber? How does it improve over the old synchronous reconciler?"},
        ],
        "senior": [
            {"type": "design", "q": "Design a component library with theming, accessibility, and composable APIs. What's the architecture?"},
            {"type": "conceptual", "q": "Explain React concurrent features — Suspense, transitions, useDeferredValue."},
            {"type": "scenario", "q": "You need to split a monolithic React app into micro-frontends. How do you approach this?"},
        ],
    },
    "typescript": {
        "beginner": [
            {"type": "conceptual", "q": "What is TypeScript and what are its main advantages over plain JavaScript?"},
            {"type": "practical", "q": "What is the difference between 'any' and 'unknown'? When do you use each?"},
        ],
        "junior": [
            {"type": "conceptual", "q": "Explain TypeScript generics with a practical example from something you've built."},
            {"type": "practical", "q": "Walk me through utility types — Partial, Required, Pick, Omit, and Record."},
            {"type": "conceptual", "q": "What is type narrowing? Give me examples of different narrowing techniques."},
        ],
        "mid": [
            {"type": "conceptual", "q": "Explain conditional types and the 'infer' keyword with a real-world example."},
            {"type": "design", "q": "Design a type-safe API client using TypeScript generics. What does the interface look like?"},
        ],
        "senior": [
            {"type": "design", "q": "Build a type-safe query builder in TypeScript. Walk me through the type system design."},
            {"type": "scenario", "q": "You're migrating 200k lines of JavaScript to TypeScript incrementally. What's your strategy?"},
            {"type": "conceptual", "q": "Explain covariance and contravariance in TypeScript. When does it actually matter?"},
        ],
    },
    "sql": {
        "beginner": [
            {"type": "conceptual", "q": "Explain the difference between INNER JOIN, LEFT JOIN, and RIGHT JOIN with a real example."},
            {"type": "practical", "q": "Write a query to find the second-highest salary in an employee table."},
        ],
        "junior": [
            {"type": "conceptual", "q": "How do B-tree indexes work? When do they help and when can they hurt?"},
            {"type": "conceptual", "q": "Explain ACID properties and what happens if one is violated."},
            {"type": "practical", "q": "Explain SQL window functions. Give me a practical example like running totals."},
        ],
        "mid": [
            {"type": "practical", "q": "A query that was fast is now slow after the table grew to 100M rows. Walk me through your debugging."},
            {"type": "conceptual", "q": "Explain transaction isolation levels — what read phenomena does each level prevent?"},
            {"type": "conceptual", "q": "How does PostgreSQL's MVCC work? How does it affect reads, writes, and vacuuming?"},
        ],
        "senior": [
            {"type": "design", "q": "Design a sharding strategy for a PostgreSQL database that has outgrown a single server."},
            {"type": "scenario", "q": "How do you run a schema migration on a 500M row table without taking downtime?"},
        ],
    },
    "docker": {
        "beginner": [
            {"type": "conceptual", "q": "Explain the difference between a Docker container and a virtual machine."},
            {"type": "practical", "q": "Walk me through a Dockerfile for a Python web app — what are the key instructions?"},
        ],
        "junior": [
            {"type": "conceptual", "q": "Explain Docker layers and image caching. How do you structure a Dockerfile to maximize cache hits?"},
            {"type": "practical", "q": "What are multi-stage builds? Show me how you'd use one to reduce a production image size."},
        ],
        "mid": [
            {"type": "conceptual", "q": "How do Docker's control groups and namespaces actually provide container isolation?"},
            {"type": "practical", "q": "How do you handle secrets in Docker? What are the most common mistakes people make?"},
        ],
        "senior": [
            {"type": "design", "q": "Design a container security hardening strategy for a fintech production environment."},
            {"type": "conceptual", "q": "Explain container runtimes — runc, containerd, CRI-O. When does the difference matter?"},
        ],
    },
    "kubernetes": {
        "beginner": [
            {"type": "conceptual", "q": "What problem does Kubernetes solve? When would you NOT use it?"},
            {"type": "conceptual", "q": "Explain the difference between a Pod, Deployment, ReplicaSet, and Service."},
        ],
        "junior": [
            {"type": "conceptual", "q": "Explain liveness vs readiness probes. What happens when each one fails?"},
            {"type": "practical", "q": "What are resource requests vs limits? What happens if a container exceeds its memory limit?"},
            {"type": "scenario", "q": "A pod is stuck in CrashLoopBackOff. Walk me through your debugging process."},
        ],
        "mid": [
            {"type": "conceptual", "q": "Explain the Kubernetes control plane — API server, etcd, scheduler, and controller manager."},
            {"type": "practical", "q": "How does a Horizontal Pod Autoscaler work? What metrics can you scale on beyond CPU?"},
        ],
        "senior": [
            {"type": "design", "q": "Design a multi-cluster Kubernetes strategy for a globally distributed, high-availability app."},
            {"type": "conceptual", "q": "Explain the operator pattern and CRDs. When would you build a custom operator?"},
        ],
    },
    "aws": {
        "beginner": [
            {"type": "conceptual", "q": "Explain the difference between EC2, Lambda, and ECS. When do you reach for each?"},
            {"type": "conceptual", "q": "What is IAM? Explain roles vs policies and the principle of least privilege."},
        ],
        "junior": [
            {"type": "conceptual", "q": "Explain VPC networking — subnets, route tables, NAT gateways, security groups, NACLs."},
            {"type": "practical", "q": "What is the difference between SQS and SNS? When do you combine them?"},
        ],
        "mid": [
            {"type": "design", "q": "Design a serverless REST API that can handle 10,000 RPS. What AWS services do you use?"},
            {"type": "practical", "q": "How do you optimize AWS costs for a service that has 10x traffic spikes?"},
        ],
        "senior": [
            {"type": "design", "q": "Design a multi-region active-active architecture with RTO under 1 minute."},
            {"type": "scenario", "q": "How would you migrate a monolith to microservices in AWS with zero downtime?"},
        ],
    },
    "ml": {
        "beginner": [
            {"type": "conceptual", "q": "What is the difference between supervised, unsupervised, and reinforcement learning?"},
            {"type": "conceptual", "q": "Explain overfitting — how do you detect it and what are your go-to fixes?"},
        ],
        "junior": [
            {"type": "conceptual", "q": "Explain the bias-variance tradeoff in practical terms with an example."},
            {"type": "conceptual", "q": "What are precision, recall, and F1 score? When do you optimize for each metric?"},
            {"type": "practical", "q": "How do you handle class imbalance in a classification problem?"},
        ],
        "mid": [
            {"type": "conceptual", "q": "Explain the attention mechanism and how it powers transformers. What problem does it solve?"},
            {"type": "scenario", "q": "Your model performs great in validation but poorly in production. What are the likely causes?"},
        ],
        "senior": [
            {"type": "design", "q": "Design an ML platform for training, evaluating, and serving 50+ models in production."},
            {"type": "scenario", "q": "Your production model's performance is degrading over time. How do you detect and fix data drift?"},
        ],
    },
    "nodejs": {
        "beginner": [
            {"type": "conceptual", "q": "What is Node.js and what makes it different from browser JavaScript?"},
            {"type": "practical", "q": "Explain how Express.js middleware works. Write me a simple logging middleware."},
        ],
        "junior": [
            {"type": "conceptual", "q": "Explain Node.js's event loop — what are the phases and what runs in each?"},
            {"type": "practical", "q": "Explain streams in Node.js. How would you use them to process a large file efficiently?"},
            {"type": "scenario", "q": "Your Node.js API is slow under load. How do you profile it and find the bottleneck?"},
        ],
        "mid": [
            {"type": "conceptual", "q": "Explain backpressure in Node.js streams and how you handle it."},
            {"type": "scenario", "q": "Your Node.js process memory grows until it crashes every 24 hours. Walk me through your diagnosis."},
        ],
        "senior": [
            {"type": "design", "q": "Design a real-time notification system in Node.js handling 100k concurrent connections."},
            {"type": "design", "q": "How do you build fault-tolerant microservices in Node.js? What patterns do you use?"},
        ],
    },
}

FAISS_INDEX_PATH = "/tmp/talentscout_faiss.index"
FAISS_META_PATH = "/tmp/talentscout_meta.pkl"

class RAGEngine:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict] = []
        self._load_or_build()

    def get_all_questions(self) -> List[Dict]:
        questions = []
        for tech, levels in QUESTION_BANK.items():
            for level, qs in levels.items():
                for q in qs:
                    questions.append({**q, "tech": tech, "level": level})
        return questions

    def _load_or_build(self):
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_META_PATH):
            self.index = faiss.read_index(FAISS_INDEX_PATH)
            with open(FAISS_META_PATH, "rb") as f:
                self.metadata = pickle.load(f)
            print(f"✅ FAISS index loaded: {self.index.ntotal} vectors")
        else:
            self._build_index()

    def _build_index(self):
        questions = self.get_all_questions()
        texts = [f"{q['tech']} {q['level']} {q['type']}: {q['q']}" for q in questions]
        embeddings = self.model.encode(texts, show_progress_bar=True, batch_size=32)
        embeddings = np.array(embeddings).astype("float32")
        faiss.normalize_L2(embeddings)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner product = cosine similarity after L2 norm
        self.index.add(embeddings)
        self.metadata = questions
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        with open(FAISS_META_PATH, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"✅ FAISS index built: {self.index.ntotal} vectors, dim={dim}")

    def retrieve(
        self,
        tech: str,
        level: str,
        already_asked: List[str],
        top_k: int = 5,
        query_override: Optional[str] = None,
    ) -> List[Dict]:
        """Retrieve top-k relevant questions for a tech+level, excluding already-asked ones."""
        query = query_override or f"{tech} {level} interview question technical"
        embedding = self.model.encode([query], show_progress_bar=False)
        embedding = np.array(embedding).astype("float32")
        faiss.normalize_L2(embedding)

        scores, indices = self.index.search(embedding, min(top_k * 4, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            if meta["tech"].lower() != tech.lower():
                continue
            if meta["level"] != level:
                continue
            if meta["q"] in already_asked:
                continue
            results.append({**meta, "score": float(score)})
            if len(results) >= top_k:
                break

        # Fallback: if not enough found, relax level filter
        if len(results) < 2:
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.metadata):
                    continue
                meta = self.metadata[idx]
                if meta["tech"].lower() != tech.lower():
                    continue
                if meta["q"] in already_asked:
                    continue
                if meta not in results:
                    results.append({**meta, "score": float(score)})
                if len(results) >= top_k:
                    break

        return results

    def get_questions_for_prompt(
        self,
        tech_order: List[str],
        level: str,
        already_asked: List[str],
    ) -> Dict[str, List[Dict]]:
        """Get curated questions for each tech in the order for the system prompt."""
        result = {}
        for tech in tech_order[:4]:
            qs = self.retrieve(tech, level, already_asked, top_k=3)
            if qs:
                result[tech] = qs
        return result

# Singleton
_rag_instance = None

def get_rag() -> RAGEngine:
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGEngine()
    return _rag_instance
