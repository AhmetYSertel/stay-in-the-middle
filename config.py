"""
config.py — Centralised configuration for the UAB experimental framework.
All hyperparameters, paths, and constants live here.
Synced with generate_notebook.py — keep both in lockstep.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

# ── Filler / distractor text ──────────────────────────────────────────────────
# 24 diverse paragraphs (~120 tokens each) used to pad contexts.
# Drawn from public-domain, Wikipedia-style prose on varied topics.
PAUL_GRAHAM_PARAGRAPHS: List[str] = [
    "The most surprising thing about starting a company is discovering how much of "
    "the work turns out to be logistics rather than innovation. Vision matters, but "
    "every strategic decision ultimately decomposes into thousands of small, concrete "
    "choices about people, processes, and priorities. Founders who grasp this early "
    "spend less time theorising and more time shipping.",

    "Programming languages are not just tools for instructing computers; they are "
    "frameworks for thought. The language you use shapes the problems you can see. "
    "A language that makes certain abstractions cheap encourages you to reach for "
    "them even when a simpler solution exists. This is why studying multiple "
    "paradigms — functional, object-oriented, logic — makes you a better programmer "
    "regardless of which one you use day to day.",

    "Throughout the nineteenth century, the Industrial Revolution transformed "
    "European societies from predominantly agrarian economies into urbanised, "
    "factory-based ones. Steam power, railways, and mechanised textile production "
    "created new classes of industrial workers and factory owners. The social "
    "consequences were profound: urbanisation accelerated, traditional craft skills "
    "became obsolete, and new forms of political organisation emerged to represent "
    "the interests of labour.",

    "Photosynthesis is the process by which plants, algae, and certain bacteria "
    "convert light energy into chemical energy stored as glucose. In the light "
    "reactions, chlorophyll absorbs photons and uses the energy to split water "
    "molecules, releasing oxygen as a byproduct. The Calvin cycle then uses "
    "the resulting ATP and NADPH to fix atmospheric carbon dioxide into organic "
    "compounds. Without photosynthesis, the oxygen-rich atmosphere that sustains "
    "most life on Earth would not exist.",

    "The concept of the multiverse arises naturally from several independent "
    "branches of modern physics. Inflationary cosmology predicts that our "
    "observable universe is just one bubble in an eternally inflating sea of "
    "spacetime. Quantum mechanics, in the many-worlds interpretation, holds that "
    "every measurement spawns a branching of reality. String theory's landscape "
    "of possible vacuum states suggests vast numbers of universes with different "
    "physical constants. Whether any of these frameworks constitutes a genuinely "
    "scientific claim remains actively debated.",

    "Renaissance humanism represented a decisive shift in European intellectual "
    "life, moving the centre of gravity from theological concerns to the study "
    "of classical antiquity and human achievement. Scholars such as Petrarch and "
    "Erasmus championed grammar, rhetoric, poetry, history, and moral philosophy "
    "as the disciplines most worthy of a free person. This curriculum, inherited "
    "from ancient Rome, became the model for European education for several "
    "centuries and shaped the ideals of reason, eloquence, and civic virtue that "
    "still resonate in liberal-arts traditions today.",

    "Machine learning models learn by adjusting their parameters to minimise a "
    "loss function computed on training data. The most widely used optimisation "
    "algorithm, stochastic gradient descent, updates parameters in the direction "
    "that reduces the loss most steeply, using gradients computed on random "
    "mini-batches. Variants such as Adam adapt the learning rate per parameter, "
    "leading to faster convergence on most tasks. Regularisation techniques like "
    "dropout and weight decay prevent models from memorising training examples "
    "and help them generalise to unseen data.",

    "The Amazon rainforest covers approximately 5.5 million square kilometres "
    "and harbours an estimated ten percent of all species on Earth. Its dense "
    "canopy acts as a global carbon sink, absorbing hundreds of millions of tonnes "
    "of carbon dioxide each year. The forest generates its own rainfall through "
    "transpiration, creating what scientists call flying rivers — aerial flows of "
    "moisture that feed agriculture across South America. Deforestation disrupts "
    "these cycles, with consequences that extend far beyond the immediate region.",

    "The development of the transistor at Bell Labs in 1947 set in motion a chain "
    "of innovations that transformed every aspect of modern life. By replacing "
    "vacuum tubes with solid-state devices, engineers made electronics smaller, "
    "cheaper, and more reliable. Integrated circuits placed millions of transistors "
    "on a single chip, enabling personal computers, mobile phones, and the Internet. "
    "Moore's Law — the observation that transistor density doubles roughly every "
    "two years — guided decades of semiconductor roadmaps and became a self-fulfilling "
    "prophecy through enormous investment in fabrication technology.",

    "Keynesian economics, developed in response to the Great Depression, argues "
    "that aggregate demand is the primary driver of economic output in the short "
    "run. When private spending collapses, governments can stabilise the economy "
    "through deficit-financed public expenditure. Critics, particularly monetarists "
    "and supply-side economists, contend that such interventions crowd out private "
    "investment and generate inflation. The debate between active fiscal management "
    "and rules-based restraint has shaped economic policy for nearly a century and "
    "remains unresolved.",

    "The human immune system employs two complementary defence strategies: innate "
    "immunity, which responds rapidly to generic molecular patterns associated with "
    "pathogens, and adaptive immunity, which generates highly specific antibodies "
    "and T cells tailored to a particular antigen. Vaccines exploit adaptive "
    "immunity by presenting the immune system with a harmless version of a pathogen, "
    "training it to respond swiftly and effectively upon real exposure. The "
    "development of mRNA vaccines demonstrated that this training signal could "
    "be encoded genetically and delivered directly into cells.",

    "Ancient Rome's legal system is one of its most enduring legacies. Roman jurists "
    "developed sophisticated doctrines of property, contract, tort, and family law "
    "that were codified under the Emperor Justinian in the sixth century CE. The "
    "Corpus Juris Civilis became the foundation of civil-law traditions across "
    "continental Europe, Latin America, and many other regions. Common-law systems "
    "in Britain and its former colonies developed differently, but both traditions "
    "share Roman concepts such as legal personhood, the distinction between public "
    "and private law, and the principle that laws should be written and knowable.",

    "Stars are formed when clouds of gas and dust — primarily hydrogen — collapse "
    "under their own gravity. As the cloud contracts, gravitational potential energy "
    "converts to heat, raising the core temperature until nuclear fusion ignites. "
    "The star then enters a stable phase called the main sequence, during which "
    "it converts hydrogen to helium for billions of years. When hydrogen is "
    "exhausted, the star's fate depends on its mass: low-mass stars become white "
    "dwarfs, while massive stars explode as supernovae, seeding the interstellar "
    "medium with heavy elements forged in their cores.",

    "The Silk Road was not a single road but a network of overland and maritime "
    "trade routes connecting China, Central Asia, the Middle East, and the "
    "Mediterranean from roughly the second century BCE to the fifteenth century CE. "
    "Along these routes travelled silk, spices, glassware, and paper, but also "
    "religions, diseases, technologies, and ideas. Buddhism spread from India to "
    "East Asia, while Islam and Christianity followed trade networks westward and "
    "eastward respectively. The Black Death of the fourteenth century also "
    "propagated along these corridors.",

    "Game theory analyses strategic interaction among rational agents whose outcomes "
    "depend on each other's choices. The Nash equilibrium, named after mathematician "
    "John Nash, describes a state in which no player can improve their payoff by "
    "unilaterally changing strategy. The prisoner's dilemma illustrates how "
    "individually rational choices can produce collectively suboptimal outcomes, "
    "providing a framework for understanding cooperation failures in economics, "
    "politics, and evolutionary biology. Mechanism design — sometimes called "
    "reverse game theory — asks how to structure games so that equilibrium behaviour "
    "produces desired social outcomes.",

    "The printing press, introduced to Europe by Johannes Gutenberg around 1440, "
    "did not merely accelerate the diffusion of existing ideas; it restructured "
    "the entire information ecosystem. Books became cheap enough for a growing "
    "merchant class to own. Standardised orthography and grammar emerged from "
    "the need to produce consistent editions at scale. The Reformation exploited "
    "the press to circulate vernacular translations of scripture and polemical "
    "tracts faster than church authorities could suppress them. The newspaper, "
    "the scientific journal, and eventually the novel all emerged from the "
    "new print culture.",

    "Plate tectonics provides a unified explanation for earthquakes, volcanoes, "
    "mountain formation, and the distribution of fossils. Earth's lithosphere is "
    "broken into roughly a dozen major plates that float on the semi-fluid "
    "asthenosphere and move a few centimetres per year. Where plates converge, "
    "one may subduct beneath the other, generating deep earthquakes and volcanic "
    "arcs. Where they diverge, new oceanic crust forms at mid-ocean ridges. "
    "The theory, consolidated in the 1960s, resolved longstanding puzzles about "
    "why matching geological formations appear on opposite sides of the Atlantic.",

    "The philosophy of mind grapples with questions that are easy to state but "
    "extraordinarily hard to answer: What is consciousness? Can mental states be "
    "reduced to physical states? What is the relationship between brain processes "
    "and subjective experience? Functionalists argue that mental states are "
    "defined by their causal roles, making substrate irrelevant. Physicalists "
    "hold that minds are nothing over and above brains. Dualists maintain that "
    "mental and physical substances are irreducibly distinct. The 'hard problem' "
    "of consciousness — explaining why there is subjective experience at all — "
    "has so far resisted every proposed solution.",

    "Cryptography secures digital communication by transforming plaintext into "
    "ciphertext that can only be read by parties possessing the correct key. "
    "Symmetric encryption uses the same key for both operations and is fast but "
    "requires a secure channel to share the key. Public-key cryptography solves "
    "this by generating mathematically linked key pairs: a public key for "
    "encryption and a private key for decryption. The security of widely deployed "
    "schemes such as RSA rests on the computational difficulty of factoring large "
    "integers — a problem believed hard for classical computers but solvable by "
    "sufficiently large quantum computers.",

    "Ocean currents redistribute heat around the planet on timescales ranging "
    "from years to millennia. The thermohaline circulation, driven by differences "
    "in temperature and salinity, forms a global 'conveyor belt' that carries "
    "warm surface water toward the poles and returns cold, dense water along "
    "the ocean floor. This circulation moderates European climates, making "
    "them far warmer than latitudinal position would otherwise predict. Climate "
    "models suggest that freshwater influx from melting ice sheets could weaken "
    "the circulation, with potentially dramatic consequences for regional weather "
    "patterns.",

    "The genome of an organism is the complete set of DNA contained in its cells. "
    "In humans, the genome comprises roughly three billion base pairs organised "
    "into 23 pairs of chromosomes. Only about two percent of the genome encodes "
    "proteins; the remainder includes regulatory elements, non-coding RNA genes, "
    "transposable elements, and sequences of unknown function. The Human Genome "
    "Project, completed in 2003, provided a reference sequence that has since "
    "enabled the identification of thousands of disease-associated variants and "
    "transformed medicine, evolutionary biology, and forensic science.",

    "Abstract expressionism emerged in New York in the 1940s as a movement "
    "that prioritised spontaneous, unconscious mark-making over representational "
    "or geometric forms. Artists such as Jackson Pollock developed drip painting "
    "techniques that transferred action directly onto canvas, while Mark Rothko "
    "created large fields of luminous colour intended to evoke transcendent "
    "emotional states. The movement shifted the centre of the Western art world "
    "from Paris to New York and established the template of the artist as "
    "autonomous creator whose inner life is the primary subject matter.",

    "The agricultural revolution that began around ten thousand years ago in the "
    "Fertile Crescent transformed human societies more profoundly than any "
    "subsequent development until the Industrial Revolution. The domestication "
    "of wheat, barley, lentils, and livestock enabled food surpluses that "
    "supported specialisation of labour, permanent settlements, writing, "
    "taxation, and organised religion. It also brought new diseases transmitted "
    "from animals, increased social stratification, and, eventually, states "
    "capable of projecting power over large territories.",

    "Reinforcement learning trains agents to maximise cumulative reward through "
    "interaction with an environment. The agent takes actions, receives feedback "
    "in the form of reward signals, and updates its policy to favour actions that "
    "lead to higher long-term returns. Temporal-difference methods like Q-learning "
    "bootstrap value estimates from future predictions, enabling learning without "
    "waiting for episodes to complete. Deep reinforcement learning combines neural "
    "networks with these algorithms, achieving superhuman performance in complex "
    "games and enabling autonomous control in robotics and recommendation systems.",
]

# Needle templates
NEEDLE_TEMPLATES = [
    "The secret code is {code}.",
    "The hidden password is {code}.",
    "The special token is {code}.",
    "The access key is {code}.",
    "The verification string is {code}.",
]

MULTI_NEEDLE_LABELS = ["alpha", "beta", "gamma"]
MULTI_NEEDLE_TEMPLATES = [
    "The password for {label} is {code}.",
    "The code for {label} is {code}.",
    "The key for {label} is {code}.",
]

# ── Answer extraction prefixes (used by score_accuracy) ───────────────────────
ANSWER_PREFIXES = (
    "answer:", "the answer is", "the code is", "the secret code is",
    "the password is", "the key is", "secret code:", "code:",
    "according to the context,", "based on the context,",
    "based on the passage,", "the answer to your question is",
)

# ── Colour palette for plots ─────────────────────────────────────────────────
# Sequential blues for increasing λ, red for aggressive, grey for vanilla
PALETTE = {
    "vanilla":         "#555555",
    "uab_0.01":        "#C6DBEF",
    "uab_0.03":        "#9ECAE1",
    "uab_0.05":        "#6BAED6",
    "uab_0.08":        "#4292C6",
    "uab_0.10":        "#2171B5",
    "uab_0.15":        "#084594",
    "uab_0.20":        "#D6604D",
    "uab_0.50":        "#B2182B",
    "uab_1.00":        "#67001F",
    "context_reorder": "#F4A582",
}


@dataclass
class ExperimentConfig:
    # ── Models ──────────────────────────────────────────────────────────────────
    # Paper uses Qwen2.5-7B-Instruct only. Llama requires licence acceptance.
    models: List[str] = field(default_factory=lambda: [
        "Qwen/Qwen2.5-7B-Instruct",
    ])

    # ── UAB lambdas ───────────────────────────────────────────────────────────
    #   λ = -1.0  →  vanilla (no intervention)
    #   λ = -2.0  →  context_reorder (gold doc always first)
    #   λ = 0.01  →  optimal (paper result)
    #   λ ≥ 0.50  →  included for ablation (shows collapse)
    lambdas: List[float] = field(default_factory=lambda: [
        -1.0,   # vanilla
        0.01, 0.05, 0.10, 0.20,
        0.50, 1.00,  # ablation: collapse demonstration
        -2.0,   # context_reorder
    ])

    # ── Task 1: Needle-in-Haystack ──────────────────────────────────────────────
    nih_positions: List[float] = field(default_factory=lambda: [
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
    ])
    nih_context_lengths: List[int] = field(default_factory=lambda: [
        2048, 4096, 8192,
    ])
    nih_trials: int = 10

    # ── Task 2: Multi-Needle ────────────────────────────────────────────────────
    multi_needle_count: int = 3

    # ── Task 3: NQ-RAG ─────────────────────────────────────────────────────────
    nq_num_docs: int = 20
    nq_data_path: str = "data/nq_rag.jsonl"
    nq_max_samples: int = 200

    # ── Paths ───────────────────────────────────────────────────────────────────
    results_path: str = "results.jsonl"
    latency_path: str = "latency_results.json"
    figures_dir: str = "figures"
    tables_dir: str = "tables"

    # ── Model loading ───────────────────────────────────────────────────────────
    device: str = "cuda"
    dtype: str = "bfloat16"
    attn_implementation: str = "eager"  # MUST be "eager" for softmax hook
    device_map: str = "auto"
    use_4bit: bool = False

    # ── Generation (task-specific token budgets) ────────────────────────────────
    nih_max_new_tokens: int = 16   # NIH answer = 5 chars → 16 tokens plenty
    mn_max_new_tokens: int = 32    # multi-needle: 3 codes
    nq_max_new_tokens: int = 48    # NQ-RAG: short answer
    do_sample: bool = False

    # ── Attention capture ──────────────────────────────────────────────────────
    attn_layer_subsample: int = 4  # capture every N-th layer for Gini flatness

    # ── Latency measurement ──────────────────────────────────────────────────────
    latency_runs: int = 10

    # ── Reproducibility ──────────────────────────────────────────────────────────
    seed: int = 42

    # ── Tasks to run (None = all) ────────────────────────────────────────────────
    tasks: Optional[List[str]] = None  # ["needle", "multi_needle", "nq_rag"]

    def lambda_name(self, lv: float) -> str:
        """Human-readable name for a lambda value."""
        if lv == -1.0:
            return "vanilla"
        if lv == -2.0:
            return "context_reorder"
        return f"uab_{lv:.2f}"
