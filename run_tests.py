"""
Test runner script for the customer churn prediction project.
"""

import unittest
import sys
from pathlib import Path

def run_tests():
    """Run all unit tests for the project."""
    
    # Add tests directory to path
    tests_dir = Path(__file__).parent / "tests"
    sys.path.insert(0, str(tests_dir))
    
    # Discover and run tests
    loader = unittest.TestLoader()
    start_dir = str(tests_dir)
    suite = loader.discover(start_dir, pattern='test_*.py')
    
    # Run tests with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success: {result.wasSuccessful()}")
    print(f"{'='*50}")
    
    return result.wasSuccessful()

if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)