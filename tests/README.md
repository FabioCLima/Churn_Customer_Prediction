# Tests

Unit tests for the Churn Customer Prediction project.

## Running Tests

### Run all tests
```bash
uv run pytest
```

### Run specific test file
```bash
uv run pytest tests/test_target_preparation.py
```

### Run specific test class
```bash
uv run pytest tests/test_target_preparation.py::TestValidateBinaryTarget
```

### Run specific test method
```bash
uv run pytest tests/test_target_preparation.py::TestValidateBinaryTarget::test_valid_binary_target
```

### Run with verbose output
```bash
uv run pytest -v
```

### Run with coverage report
```bash
uv run pytest --cov=src --cov-report=html
```

## Test Structure

```
tests/
├── README.md                              # This file
├── test_target_preparation.py             # Target preparation tests
├── test_get_numerical_features.py         # Numerical feature selection tests
├── test_get_categorical_features.py       # Categorical feature selection tests
└── test_correlation_num.py                # Correlation analysis tests
```

## Test Coverage

These tests focus on edge cases and error handling, including:

- Empty DataFrames
- Missing/null values
- Invalid column names
- Invalid parameter values
- Type errors
- Edge cases in calculations

## Test Philosophy

These tests are designed for a course project and focus on:

1. **Edge Cases**: Testing boundary conditions and unusual inputs
2. **Error Handling**: Ensuring proper exceptions are raised
3. **Data Validation**: Checking data type conversions and transformations
4. **Key Functionality**: Testing core features work as expected

Note: Full code coverage is not the goal. Tests target critical paths and edge cases.
