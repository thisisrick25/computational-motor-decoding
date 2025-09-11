# Decoding Motor Intentions from Raw EEG

This project is the quintessential "hello world" of Brain-Computer Interfaces (BCIs). You will build a complete machine learning pipeline that takes raw, noisy brain signals (EEG) and decodes a person's intention to move, specifically distinguishing between the imagination of left-hand versus right-hand movement.

## **Project Goal**

To build and rigorously evaluate a machine learning model that classifies imagined left- vs. right-hand movements from multi-channel EEG data, achieving an accuracy significantly higher than random chance (50%).

## **Core Concepts You Will Master**

- **Neuro-Signal Processing:** This is the heart of the project. You will learn the critical steps of cleaning and preparing EEG data, including:

  - **Band-pass filtering:** Isolating the specific brain frequencies (mu and beta rhythms, ~8-30 Hz) that are modulated by motor activity.
  - **Notch filtering:** Removing pervasive electrical line noise (50 or 60 Hz) that contaminates the brain signal.
  - **Epoching:** Segmenting continuous data into discrete, time-locked trials or "epochs" that represent individual imagined movements.

- **Feature Engineering for EEG:** You will implement **Common Spatial Patterns (CSP)**, a powerful algorithm that is the gold standard for this task. Conceptually, CSP finds optimal spatial projections (combinations of EEG channels) that maximize the variance for one class while minimizing it for the other, making the two conditions highly separable.

- **Neuroscience of Motor Imagery:** You'll gain a practical understanding of **event-related desynchronization (ERD)**. This is the phenomenon where the mu-rhythm (an 8-12 Hz brainwave prominent over the motor cortex) _decreases_ in power when a person performs or imagines a movement. Your CSP algorithm will learn to detect this localized power decrease.

- **Robust Machine Learning:** You will learn that for well-posed problems with excellent feature engineering, a simple, interpretable, and computationally efficient model like **Linear Discriminant Analysis (LDA)** is often superior to more complex "black box" models.

- **Scientific Validation:** You will learn how to properly evaluate a BCI model using a pipeline approach with **cross-validation** to get a reliable and unbiased estimate of its performance.

## **Project Steps: A Detailed Walkthrough**

1. **Step 1: Environment Setup and Data Acquisition**

    - Install the necessary Python libraries: `mne`, `scikit-learn`, `numpy`, `matplotlib`.
    - Download the **BCI Competition IV Dataset 2a**. This is a famous public dataset containing EEG from 9 subjects performing four motor imagery tasks. For this project, you will focus on just two tasks: "left hand" and "right hand".
    - Familiarize yourself with the data format: it will include the raw EEG data, a list of event markers (indicating when each trial started and what type it was), and channel locations.

2. **Step 2: Load and Explore the Data**

    - Use the `mne.io.read_raw_gdf()` function to load one subject's data file.
    - Visualize the raw signal using `raw.plot()`. You will likely see a very noisy signal.
    - Plot the Power Spectral Density (PSD) using `raw.plot_psd()`. Look for a large peak at 50 or 60 Hz (line noise) and a smaller peak around 10 Hz (the alpha/mu rhythm). This confirms what you need to filter out and what you need to keep.

3. **Step 3: Preprocessing the Signal**

    - Apply a **band-pass filter** to the raw data, keeping frequencies between approximately 8 Hz and 30 Hz. This isolates the mu and beta bands.
    - Apply a **notch filter** to remove the 50 Hz (or 60 Hz, depending on the data's origin) electrical line noise.
    - Use MNE to read the event markers from the data file.

4. **Step 4: Epoching - Creating Trials**

    - Use the event markers to segment the continuous filtered data into epochs. An epoch should start shortly before the instruction and last for a few seconds (e.g., a 4-second window).
    - You will create a collection of epochs, labeled either "left hand" or "right hand." This is now your labeled dataset.

5. **Step 5: The CSP Feature Extraction**

    - Instantiate the `mne.decoding.CSP` object. Set the number of components (e.g., `n_components=4`).
    - Use the CSP object to `fit_transform` your epoched data and its labels. This will take your `(n_epochs, n_channels, n_times)` data and transform it into a clean feature matrix of shape `(n_epochs, n_csp_components)`.

6. **Step 6: Classification**

    - Create a standard `scikit-learn` classifier, for example, `sklearn.discriminant_analysis.LinearDiscriminantAnalysis()`.
    - The features from the CSP step are now the input (`X`) and the trial labels are the target (`y`) for your classifier.

7. **Step 7: Putting it all Together and Evaluating**
    - The best practice is to combine the CSP and LDA steps into a single `scikit-learn` **Pipeline**. This prevents data leakage during cross-validation.
    - Use `sklearn.model_selection.cross_val_score` with your pipeline and the full set of epochs to get an array of accuracy scores.
    - Calculate the mean and standard deviation of these scores. A result of > 70% is considered good for this dataset.
    - **Crucial Interpretation:** Use `csp.plot_patterns()` to visualize the spatial filters your model learned. You should see patterns that are localized over the left and right motor cortices, providing neuroscientific validation for your model's strategy.

## **Why This Project is a Foundational First Step**

This project is the perfect synthesis of neuroscience, signal processing, and machine learning. It's not an abstract exercise; it's a direct simulation of the core technology behind controlling a prosthetic limb or a cursor with your mind. It forces you to confront the messiness of real biological data and teaches you that a deep understanding of the problem domain (knowing to look for mu-rhythms) leads to elegant and effective solutions.

## **Resources**

- **Core Library:** [MNE-Python](https://mne.tools/stable/index.html) - The documentation and examples are your most valuable resource.
- **The Key Tutorial:** [MNE: Decoding Motor Imagery EEG data using Common Spatial Patterns](https://mne.tools/stable/auto_examples/decoding/plot_decoding_csp_eeg.html) - This is a direct, code-based walkthrough of this exact project. Your goal is to understand it, replicate it, and then be able to explain it.
- **Dataset:** [BCI Competition IV - Dataset 2a Description (PDF)](http://www.bbci.de/competition/iv/desc_2a.pdf) - Read this to understand the experimental setup, timings, and data structure.
- **Conceptual Video:** [YouTube: What is EEG and How Does It Work?](https://www.youtube.com/watch?v=1-ZqwqH__0g) - A good primer on the technology generating the data.

## **Go Further Challenges**

1. **Go Multi-Class:** Expand your classifier to handle all four imagined movements in the dataset (left hand, right hand, feet, tongue). Analyze the confusion matrix: which movements are hardest for the BCI to distinguish?
2. **Compare to Deep Learning:** Preprocess the data in the same way, but instead of CSP+LDA, feed the epoched data into a specialized deep learning architecture like **EEGNet** or **ShallowConvNet**. How does the performance and training time compare? Is it more or less interpretable?
3. **Analyze Subject Variability:** Run your entire pipeline separately for each of the 9 subjects. Plot the final cross-validated accuracy for each subject. You will discover one of the biggest challenges in BCI: performance varies dramatically between individuals.
4. **Visualize the Neuroscience:** Use MNE's time-frequency analysis tools (e.g., `tfr_morlet`) on the epochs to create plots that explicitly show the power decrease (the blueish color) in the ~10 Hz band over the motor cortex after the trial begins. This provides direct visual confirmation of the ERD effect your classifier is exploiting.
