import os
import stat
import tempfile
import unittest
from pathlib import Path

from pipeline.configs.models import SamplingCombination, TaskUnit
from pipeline.sandbox import SandboxManager


class SandboxManagerTests(unittest.TestCase):
    @unittest.skipIf(os.name != "posix", "POSIX mode bits are required")
    def test_prepare_source_files_makes_workspace_container_writable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "source_data"
            staging_dir = root / "staging"
            domain_dir = source_dir / "Law_md"
            domain_dir.mkdir(parents=True)
            source_file = domain_dir / "book.md"
            source_file.write_text("# book\n", encoding="utf-8")

            task = TaskUnit(
                task_id="strict__per_domain_Law_md_5",
                model_name="Qwen3.5-27B",
                config_name="strict",
                sampling_combo=SamplingCombination(
                    combo_id="per_domain_Law_md_5",
                    domains=["Law_md"],
                    sample_size=5,
                    is_mixed=False,
                ),
                sampled_files=["Law_md/book.md"],
            )

            manager = SandboxManager(staging_dir, source_dir)
            workspace, container_source = manager.prepare_source_files(
                task, {"Law_md": [source_file]}
            )

            self.assertEqual(container_source, "/workspace/source")
            self.assertEqual(stat.S_IMODE(workspace.stat().st_mode), 0o777)
            self.assertEqual(stat.S_IMODE((workspace / "source").stat().st_mode), 0o777)
            self.assertEqual(stat.S_IMODE((workspace / "project").stat().st_mode), 0o777)
            self.assertEqual(
                stat.S_IMODE((workspace / "source" / "Law_md").stat().st_mode),
                0o777,
            )
            self.assertEqual(
                stat.S_IMODE((workspace / "source" / "Law_md" / "book.md").stat().st_mode),
                0o666,
            )


if __name__ == "__main__":
    unittest.main()
