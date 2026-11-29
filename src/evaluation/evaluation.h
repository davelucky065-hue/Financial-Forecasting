#ifndef EVALUATION_H
#define EVALUATION_H

#include "../data/stockdata.h"
#include <vector>
#include <string>
#include <cstddef>

/**
 * @brief Represents step-by-step price comparison data between actual and predicted points.
 */
struct StepComparison {
    int step;
    std::string date;
    double actual;
    double predicted;
    double absError;
    double pctError;
    bool isPctErrorValid;
    bool directionMatched;

    StepComparison()
        : step(0), date(""), actual(0.0), predicted(0.0),
          absError(0.0), pctError(0.0), isPctErrorValid(false), directionMatched(false) {}
};

/**
 * @brief Holds evaluation metrics comparing predicted values against actual values.
 * Preserves complete backward compatibility with existing project structures while
 * adding comprehensive diagnostic fields.
 */
struct EvaluationMetrics {
    double mae;                 // Mean Absolute Error ($)
    double mape;                // Mean Absolute Percentage Error (%)
    double mse;                 // Mean Squared Error
    double rmse;                // Root Mean Squared Error ($)
    double directionalAccuracy; // Directional Accuracy (%)
    int sampleCount;            // Number of valid evaluated periods

    // Enhanced diagnostic and verification metrics
    int validMapeCount;         // Number of non-zero actual price periods used for MAPE
    bool isMapeValid;           // True if at least one non-zero actual price was evaluated
    double minAbsError;         // Minimum absolute error ($)
    double maxAbsError;         // Maximum absolute error ($)
    double meanSignedError;     // Mean Signed Error (forecast bias: + overprediction, - underprediction)
    int skippedInvalidCount;    // Count of NaN / Inf / invalid data points safely skipped
    bool hasMismatchedLengths;  // True if actual and predicted input sizes differed
    size_t actualSize;          // Original size of actual prices vector
    size_t predictedSize;       // Original size of predicted prices vector

    EvaluationMetrics()
        : mae(0.0), mape(0.0), mse(0.0), rmse(0.0), directionalAccuracy(0.0), sampleCount(0),
          validMapeCount(0), isMapeValid(false), minAbsError(0.0), maxAbsError(0.0),
          meanSignedError(0.0), skippedInvalidCount(0), hasMismatchedLengths(false),
          actualSize(0), predictedSize(0) {}
};

/**
 * @brief Computes standard and robust statistical accuracy metrics for time-series forecasting.
 */
class Evaluator {
public:
    Evaluator();

    /**
     * @brief Computes all evaluation metrics: MAE, MAPE, MSE, RMSE, and Directional Accuracy.
     * Robustly handles empty inputs, mismatched vector lengths, non-finite values (NaN/Inf),
     * and division-by-zero cases.
     * 
     * @param actual Actual ground-truth stock prices.
     * @param predicted Forecasted stock prices.
     * @param baselinePrice Last known price prior to forecast horizon (used for directional accuracy).
     * @return EvaluationMetrics Struct with calculated metrics and safety diagnostics.
     */
    static EvaluationMetrics calculateMetrics(
        const std::vector<double>& actual,
        const std::vector<double>& predicted,
        double baselinePrice = 0.0
    );

    /**
     * @brief Computes Mean Absolute Error (MAE).
     * MAE = (1 / n) * sum(|actual[i] - predicted[i]|)
     * @param actual Actual prices.
     * @param predicted Predicted prices.
     * @return double MAE value in currency units ($), or 0.0 if empty/invalid.
     */
    static double calculateMAE(const std::vector<double>& actual, const std::vector<double>& predicted);

    /**
     * @brief Computes Mean Absolute Percentage Error (MAPE).
     * Excludes zero actual prices from the denominator to prevent division by zero.
     * @param actual Actual prices.
     * @param predicted Predicted prices.
     * @return double MAPE percentage (0.0 to 100+%), or 0.0 if no valid non-zero actuals exist.
     */
    static double calculateMAPE(const std::vector<double>& actual, const std::vector<double>& predicted);

    /**
     * @brief Computes Mean Squared Error (MSE).
     * @param actual Actual prices.
     * @param predicted Predicted prices.
     * @return double MSE value, or 0.0 if empty/invalid.
     */
    static double calculateMSE(const std::vector<double>& actual, const std::vector<double>& predicted);

    /**
     * @brief Computes Root Mean Squared Error (RMSE).
     * RMSE = sqrt(MSE)
     * @param actual Actual prices.
     * @param predicted Predicted prices.
     * @return double RMSE value in currency units ($), or 0.0 if empty/invalid.
     */
    static double calculateRMSE(const std::vector<double>& actual, const std::vector<double>& predicted);

    /**
     * @brief Computes Directional Accuracy (Percentage of correct price movement predictions).
     * Uses baselinePrice for step 0 when valid (> 0.0).
     * @param actual Actual prices.
     * @param predicted Predicted prices.
     * @param baselinePrice Prior known price.
     * @return double Percentage (0.0% to 100.0%).
     */
    static double calculateDirectionalAccuracy(
        const std::vector<double>& actual,
        const std::vector<double>& predicted,
        double baselinePrice = 0.0
    );

    /**
     * @brief Performs detailed step-by-step price comparison between actual and predicted vectors.
     * @param actual Actual prices.
     * @param predicted Predicted prices.
     * @param baselinePrice Prior price before step 0.
     * @param dates Optional list of date strings for table formatting.
     * @return std::vector<StepComparison> Detailed comparison for each step.
     */
    static std::vector<StepComparison> comparePrices(
        const std::vector<double>& actual,
        const std::vector<double>& predicted,
        double baselinePrice = 0.0,
        const std::vector<std::string>& dates = {}
    );

    /**
     * @brief Prints a formatted, professional evaluation report to standard output.
     * Compatible with project output parsers while providing rich diagnostics.
     * @param metrics Calculated evaluation metrics.
     * @param result Detailed forecast result with dates, actual, and predicted prices.
     */
    static void printReport(
        const EvaluationMetrics& metrics,
        const ForecastResult& result
    );

    /**
     * @brief Prints a formatted evaluation report from raw price vectors.
     * @param metrics Calculated evaluation metrics.
     * @param actual Actual prices.
     * @param predicted Predicted prices.
     * @param dates Optional dates for each step.
     * @param dtwDistance Optional DTW distance.
     * @param matchedStart Optional historical regime start index.
     * @param matchedEnd Optional historical regime end index.
     */
    static void printReport(
        const EvaluationMetrics& metrics,
        const std::vector<double>& actual,
        const std::vector<double>& predicted,
        const std::vector<std::string>& dates = {},
        double dtwDistance = 0.0,
        int matchedStart = -1,
        int matchedEnd = -1
    );

private:
    /**
     * @brief Checks if a floating point value is valid (not NaN and not Infinite).
     */
    static bool isValidNumber(double value);
};

#endif // EVALUATION_H
