import unittest

from agentx_kv_sim.radix_kv import EvictionPolicy, MultiTierRadixKVCache
from agentx_kv_sim.replayer import DiscreteEventReplayer, ReplayConfig
from agentx_kv_sim.weka_loader import generate_synthetic_weka_corpus


class TestAgentXKVSim(unittest.TestCase):
    def test_synthetic_weka_dag_structure(self) -> None:
        corpus = generate_synthetic_weka_corpus(num_sessions=8, seed=7)
        self.assertEqual(len(corpus.sessions), 8)
        self.assertGreater(corpus.total_requests, 40)
        self.assertGreater(corpus.total_subagent_requests, 0)

    def test_radix_prefix_l1_and_l2_offload(self) -> None:
        cache = MultiTierRadixKVCache(l1_capacity_blocks=4, l2_capacity_blocks=4, policy=EvictionPolicy.LRU)
        r1 = cache.access_prefix("s1", (1, 2, 101, 102), now_ms=0.0)
        self.assertEqual(r1.misses, 4)
        # Second session shares system blocks (1, 2) and triggers eviction of (101, 102) to L2
        r2 = cache.access_prefix("s2", (1, 2, 201, 202), now_ms=10.0)
        self.assertEqual(r2.l1_hits, 2)
        self.assertEqual(r2.offload_blocks, 2)
        # Returning to s1 reloads (101, 102) from L2
        r3 = cache.access_prefix("s1", (1, 2, 101, 102), now_ms=20.0)
        self.assertEqual(r3.l1_hits, 2)
        self.assertEqual(r3.l2_hits, 2)

    def test_closed_loop_replayer_all_policies(self) -> None:
        corpus = generate_synthetic_weka_corpus(num_sessions=12, seed=42)
        for pol in EvictionPolicy:
            metrics = DiscreteEventReplayer(
                corpus,
                ReplayConfig(closed_loop=True, l1_capacity_blocks=600, l2_capacity_blocks=2400, policy=pol),
            ).run()
            self.assertEqual(metrics.total_requests, corpus.total_requests)
            self.assertGreater(metrics.total_hit_rate, 0.0)
            self.assertGreater(metrics.mean_session_jct_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
