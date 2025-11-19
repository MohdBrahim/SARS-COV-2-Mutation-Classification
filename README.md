# SARS-CoV-2 Mutation Classification using Machine Learning

## Overview
Machine learning project classifying SARS-CoV-2 mutations by frequency and genomic location. Research conducted under KAIMRC supervision using NCBI genomic data.

## Project Structure
SARS-CoV-2-Mutation-Classification/
├── data/sequences.fasta
├── notebooks/SARS_CoV_2_Classification_model_for_viral_mutations_using_ML.ipynb
├── models/ models.py
├── results/ mutation_classification_project_full.csv
└── requirements.txt

## Features

* Mutation Analysis: Extract mutations from 449 SARS-CoV-2 sequences
* ML Classification: Random Forest, SVM, Logistic Regression
* Visualization: Mutation distribution and patterns
* Model Management: Save/load trained models

## Results

* 92% accuracy with Random Forest
* 61 mutations identified and classified
* Categories: Rare (<20%), Moderate (20-60%), Frequent (>60%)

## Technologies

* Python, scikit-learn, BioPython
* pandas, matplotlib, seaborn
* Jupyter Notebook
