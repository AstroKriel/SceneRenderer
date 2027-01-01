## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from hlidskjalf.views import window_controls

##
## === TEST SUITE
##


class TestDescribeControls(unittest.TestCase):

    def test_controls_of_a_project_come_just_before_the_last(
        self,
    ) -> None:
        own_controls = list(window_controls.describe_controls())
        self.assertEqual(
            list(window_controls.describe_controls({"1": "first thing"})),
            [*own_controls[:-1], "1", "escape"],
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
