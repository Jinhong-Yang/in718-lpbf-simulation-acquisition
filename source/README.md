# IN718 LPBF scoring source, 2 December 2026

This pre-deposit snapshot contains the registered forecasting and scoring code, synthetic campaign generator and assignment design, retrospective panel scoring, and numerical checks. Source files retain their original bytes and directory relationships. Every member except SHA256.json is hashed in SHA256.json. The assignment table describes draws and campaign roles. Its rows contain no generated target values.

## Running the numerical checks

With Python 3.12, install the three CPU packages listed in requirements-cpu.txt. After extraction run the commands below from the dca_am_20261202 directory. Each command uses analytically constructed test data. Some commands write a receipt under tests. The final numerical checks of the registered physical and synthetic endpoints require the separate protocol-specified inputs, the actual public deposit and the subsequent stage receipts.

    python tests/test_certificate.py
    python development/check_decisions.py
    python tests/check_campaign_calibration.py
    python tests/check_gate_fixture.py
    python tests/check_s3_reporting.py
    python tests/check_florence_and_hatch.py
    python tests/check_retrospective_track_panels.py

## Coverage and deployment interpretation

The calibration check exercises campaign-level aggregation, a campaign with one anchor and no non-anchor observations, the worse of the two M7 source scores, and the same-family exclusion at both deployment stages. It enumerates small-sample label assignments. With distinct scores a maximum of n exchangeable calibration scores covers n/(n+1) of these assignments. A single eligible Florence family can supply a one-half rank bound only under the stated exchangeability and complete-score assumptions. Using the same family as target leaves zero eligible calibration families. Empirical coverage, harmful adoption and utility on a new independent physical campaign have no observed denominator. The fixture's positive reliability slope was chosen to expose the difference between one calibration campaign and none. Fitted physical slopes and scores are separate.

## Inputs for study reproduction

The study directory and the four q1_followup source modules share a parent. The CPU stage drivers resolve sibling input files at their original paths. The operative protocol and the two code locks identify the physical data roles, upstream archives, run ordering and file fingerprints. To run the formal panels, restore the separately referenced public-source process records and calibrated/thermal banks, including the registered H200 numerical runtime. This source archive contains no licensed measurement tables, PDFs, authenticated session information or AI-Hub source rows. The local AI-Hub task uses eight past measurements, one same-day measurement and weight 0.5.

Independent external physical validation was discontinued before data receipt. The formal 2025 G−1, real K calibration scores, and the two formal synthetic score panels are pending at package preparation. The study team will review the full feasible results before manuscript preparation.
