# -*- coding: utf-8 -*-
"""
Script to create test CSV files in the testdata folder for merging testing
"""

import pandas as pd
import numpy as np

def create_test_files():
    # Load original datasets
    acq_original = pd.read_csv("data/Acquisitions.csv")
    acquiring_original = pd.read_csv("data/Acquiring Tech Companies.csv")
    acquired_original = pd.read_csv("data/Acquired Tech Companies.csv")
    founders_original = pd.read_csv("data/Founders and Board Members.csv")

    # Create modified versions for testing

    # 1. Modified Acquisitions.csv
    acq_test = acq_original.sample(n=10, random_state=42).reset_index(drop=True)
    # Add a new company and some missing values
    new_row = pd.DataFrame({
        'Acquiring Company': ['NewTech Corp'],
        'Acquired Company': ['TestStartup Inc'],
        'Deal size class': ['Medium'],
        'Year of acquisition announcement': [2023],
        'Status': [np.nan],  # Missing value
        'Terms': ['Cash']
    })
    acq_test = pd.concat([acq_test, new_row], ignore_index=True)
    acq_test.to_csv("testdata/Acquisitions.csv", index=False)

    # 2. Modified Acquiring Tech Companies.csv
    acquiring_test = acquiring_original.sample(n=10, random_state=43).reset_index(drop=True)
    # Add a new company with extra column
    new_row_acq = pd.DataFrame({
        'Acquiring Company': ['NewTech Corp'],
        'Year Founded': [2015],
        'Market Categories': ['AI, Cloud'],
        'Total Funding ($)': [50000000],
        'Extra_Column': ['TestData']  # Extra column to test handling
    })
    acquiring_test = pd.concat([acquiring_test, new_row_acq], ignore_index=True)
    acquiring_test.to_csv("testdata/Acquiring Tech Companies.csv", index=False)

    # 3. Modified Acquired Tech Companies.csv
    acquired_test = acquired_original.sample(n=10, random_state=44).reset_index(drop=True)
    # Add a new company with missing data
    new_row_acd = pd.DataFrame({
        'Company': ['TestStartup Inc'],
        'Year Founded': [2018],
        'Market Categories': [np.nan],  # Missing value
        'Total Funding ($)': [2000000]
    })
    acquired_test = pd.concat([acquired_test, new_row_acd], ignore_index=True)
    acquired_test.to_csv("testdata/Acquired Tech Companies.csv", index=False)

    # 4. Modified Founders and Board Members.csv
    founders_test = founders_original.sample(n=5, random_state=45).reset_index(drop=True)
    # Add a new founder linked to the new company
    new_row_fnd = pd.DataFrame({
        'Name': ['Test Founder'],
        'Companies': ['NewTech Corp, TestStartup Inc']
    })
    founders_test = pd.concat([founders_test, new_row_fnd], ignore_index=True)
    founders_test.to_csv("testdata/Founders and Board Members.csv", index=False)

    print("Test CSV files created in testdata/ directory")

if __name__ == "__main__":
    create_test_files()