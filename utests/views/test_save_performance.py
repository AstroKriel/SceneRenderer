## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import tempfile
import unittest

from pathlib import Path

## local
from hlidskjalf.views.save_performance import PerformanceFile

##
## === TEST SUITE
##


class TestPerformanceFile(unittest.TestCase):

    def test_a_row_is_saved_once_per_second(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            file_path = Path(directory) / "performance" / "run.csv"
            performance_file = PerformanceFile(file_path)
            self.assertFalse(file_path.exists())
            for elapsed_seconds, frames_per_s in [(0.5, None), (1.0, 7.0), (1.5, 8.12345), (2.0, 9.0)]:
                performance_file.add_row({"frames_per_s": frames_per_s}, elapsed_seconds=elapsed_seconds)
            self.assertEqual(
                file_path.read_text(encoding="utf-8").splitlines(),
                ["elapsed_s,frames_per_s", "0.5,", "1.5,8.123"],
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
