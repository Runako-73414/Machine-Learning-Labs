Individual Project Proposal

Name: Runako Mapfungautsi

Student ID: 73414

Project Title

Mobile Money Fraud and SIM-Swap Detection Optimization System

Problem Statement

The objective of this project is to design and optimize a fraud-detection system capable of identifying fraudulent mobile money transactions, particularly account-takeover attacks associated with SIM-swap fraud. The project will focus on mobile money transactions in Zimbabwe, where platforms such as EcoCash play an important role in digital financial services. SIM-swap attacks allow fraudsters to gain control of victims' mobile accounts and perform unauthorized transactions, resulting in financial losses. The system will aim to maintain high fraud-detection performance while reducing model size and inference latency to support practical deployment on resource-constrained infrastructure.


Dataset

Dataset: African Mobile Money Fraud Dataset

Source: Hugging Face Datasets

Description:
The dataset contains mobile money transaction records designed for fraud-detection research. It includes information about transaction characteristics, mobile money platforms, fraud indicators and account activity. The project will focus on identifying records associated with Zimbabwe and EcoCash where available. Additional simulated transaction records may be generated to represent Zimbabwe-specific SIM-swap and account-takeover scenarios if the available data is insufficient.


Key Features:

Transaction amount

Country and mobile money platform

Recent SIM-card changes

Device changes

Multiple failed PIN attempts

Unusual transaction locations

Unusual transaction times

Fraud indicators and transaction labels


Target Variable:

Fraudulent or legitimate transaction
Success Metrics


Primary Metric:

Fraud Detection Performance


Target:

Achieve a fraud-detection F1-score of at least 90%, subject to dataset quality and class balance


Secondary Metrics:

Precision

Recall

Inference latency

Model size

Throughput

Deployment Constraints


The final model must aim to satisfy:

Inference latency ≤ 50 milliseconds
Model Size ≤ 5 MB

These constraints are intended to simulate deployment in resource-constrained mobile money transaction-processing environments.


Planned Optimization Techniques


The project will evaluate:

Model Pruning

Remove less important model weights to reduce model complexity and storage requirements.


Quantization

Convert model parameters to lower-precision formats to decrease model size and potentially improve inference speed.

The impact of each optimization technique will be measured using fraud-detection performance, inference latency and model-size comparisons.


Expected Outcome

The expected outcome is a compressed machine-learning-based mobile money fraud-detection system that:

Identifies fraudulent mobile money transactions, including SIM-swap-related account takeovers

Achieves a fraud-detection F1-score of at least 90%, if supported by the dataset

Meets the latency constraint of 50 milliseconds or less

Remains smaller than 5 MB

Demonstrates the effectiveness of pruning and quantization techniques

Provides an efficient approach to detecting suspicious mobile money transactions in Zimbabwe


FEASIBILITY


The project is feasible because:

Publicly available African mobile money fraud datasets provide a starting point for model development and evaluation.

Zimbabwe-specific financial inclusion data and research can provide additional context for the project.

Simulated transaction records can supplement the dataset to represent SIM-swap and account-takeover scenarios.

Python and machine-learning libraries such as Scikit-learn and PyTorch support the development and optimization of fraud-detection models.

Model pruning and quantization techniques can be applied to reduce computational and storage requirements.

The project requirements can be completed within the available development timeframe.


CONCLUSION

This project aims to develop an efficient mobile money fraud-detection system focused on identifying suspicious transactions and SIM-swap-related account takeovers in Zimbabwe. By applying model pruning and quantization techniques, the project seeks to maintain reliable fraud-detection performance while reducing computational and storage requirements. The final system will demonstrate the potential of optimized machine-learning models for real-time fraud detection in resource-constrained mobile money environments.
