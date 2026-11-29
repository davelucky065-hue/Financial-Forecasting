#include "evaluation.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <limits>
#include <algorithm>

Evaluator::Evaluator() {}

bool Evaluator::isValidNumber(double value) {
    return !std::isnan(value) && !std::isinf(value);
}

EvaluationMetrics Evaluator::calculateMetrics(
    const std::vector<double>& actual,
    const std::vector<double>& predicted,
    double baselinePrice
) {
    EvaluationMetrics metrics;
    metrics.actualSize = actual.size();
    metrics.predictedSize = predicted.size();

    // Check for empty inputs
    if (actual.empty() || predicted.empty()) {
        std::cerr << "[Warning] Evaluator: empty price vector provided (actual: " 
                  << actual.size() << ", predicted: " << predicted.size() << ").\n";
        return metrics;
    }

    // Check for mismatched vector lengths
    if (actual.size() != predicted.size()) {
        metrics.hasMismatchedLengths = true;
        std::cerr << "[Warning] Evaluator: mismatched input lengths. Actual points: "
                  << actual.size() << ", Predicted points: " << predicted.size()
                  << ". Evaluating overlapping prefix of size "
                  << std::min(actual.size(), predicted.size()) << ".\n";
    }

    size_t n = std::min(actual.size(), predicted.size());

    double sumAbsError = 0.0;
    double sumAbsPctError = 0.0;
    double sumSqError = 0.0;
    double sumSignedError = 0.0;
    double minErr = std::numeric_limits<double>::infinity();
    double maxErr = -1.0;

    int validPairCount = 0;
    int validMapeCount = 0;

    // Check baseline price validity
    bool hasValidBaseline = isValidNumber(baselinePrice) && (baselinePrice > 0.0);
    double prevActual = hasValidBaseline ? baselinePrice : 0.0;
    double prevPred = hasValidBaseline ? baselinePrice : 0.0;
    bool hasPreviousStep = hasValidBaseline;

    int correctDirectionCount = 0;
    int evaluatedDirectionSteps = 0;

    for (size_t i = 0; i < n; ++i) {
        double act = actual[i];
        double pred = predicted[i];

        // Guard against non-finite values (NaN / Infinity)
        if (!isValidNumber(act) || !isValidNumber(pred)) {
            metrics.skippedInvalidCount++;
            continue;
        }

        double absErr = std::abs(act - pred);
        double sqErr = (act - pred) * (act - pred);
        double signedErr = pred - act; // positive: overpredict, negative: underpredict

        sumAbsError += absErr;
        sumSqError += sqErr;
        sumSignedError += signedErr;

        if (absErr < minErr) minErr = absErr;
        if (absErr > maxErr) maxErr = absErr;

        validPairCount++;

        // MAPE calculation: strictly exclude zero actual values from denominator
        if (std::abs(act) > 1e-12) {
            sumAbsPctError += (absErr / std::abs(act)) * 100.0;
            validMapeCount++;
        }

        // Directional Accuracy calculation
        if (hasPreviousStep) {
            double actualChange = act - prevActual;
            double predChange = pred - prevPred;

            bool matched = false;
            // Both increased
            if (actualChange > 1e-9 && predChange > 1e-9) {
                matched = true;
            }
            // Both decreased
            else if (actualChange < -1e-9 && predChange < -1e-9) {
                matched = true;
            }
            // Both flat (no movement)
            else if (std::abs(actualChange) <= 1e-9 && std::abs(predChange) <= 1e-9) {
                matched = true;
            }

            if (matched) {
                correctDirectionCount++;
            }
            evaluatedDirectionSteps++;
        }

        prevActual = act;
        prevPred = pred;
        hasPreviousStep = true;
    }

    metrics.sampleCount = validPairCount;
    metrics.validMapeCount = validMapeCount;
    metrics.isMapeValid = (validMapeCount > 0);

    if (validPairCount > 0) {
        metrics.mae = sumAbsError / validPairCount;
        metrics.mse = sumSqError / validPairCount;
        metrics.rmse = std::sqrt(std::max(0.0, metrics.mse));
        metrics.minAbsError = (minErr == std::numeric_limits<double>::infinity()) ? 0.0 : minErr;
        metrics.maxAbsError = (maxErr < 0.0) ? 0.0 : maxErr;
        metrics.meanSignedError = sumSignedError / validPairCount;
    } else {
        metrics.mae = 0.0;
        metrics.mse = 0.0;
        metrics.rmse = 0.0;
        metrics.minAbsError = 0.0;
        metrics.maxAbsError = 0.0;
        metrics.meanSignedError = 0.0;
    }

    // Safely compute MAPE only when valid non-zero observations exist
    if (validMapeCount > 0) {
        metrics.mape = sumAbsPctError / validMapeCount;
    } else {
        metrics.mape = 0.0;
    }

    // Safely compute Directional Accuracy
    if (evaluatedDirectionSteps > 0) {
        metrics.directionalAccuracy = (static_cast<double>(correctDirectionCount) / evaluatedDirectionSteps) * 100.0;
    } else {
        metrics.directionalAccuracy = 0.0;
    }

    return metrics;
}

double Evaluator::calculateMAE(const std::vector<double>& actual, const std::vector<double>& predicted) {
    EvaluationMetrics m = calculateMetrics(actual, predicted, 0.0);
    return m.mae;
}

double Evaluator::calculateMAPE(const std::vector<double>& actual, const std::vector<double>& predicted) {
    EvaluationMetrics m = calculateMetrics(actual, predicted, 0.0);
    return m.mape;
}

double Evaluator::calculateMSE(const std::vector<double>& actual, const std::vector<double>& predicted) {
    EvaluationMetrics m = calculateMetrics(actual, predicted, 0.0);
    return m.mse;
}

double Evaluator::calculateRMSE(const std::vector<double>& actual, const std::vector<double>& predicted) {
    EvaluationMetrics m = calculateMetrics(actual, predicted, 0.0);
    return m.rmse;
}

double Evaluator::calculateDirectionalAccuracy(
    const std::vector<double>& actual,
    const std::vector<double>& predicted,
    double baselinePrice
) {
    EvaluationMetrics m = calculateMetrics(actual, predicted, baselinePrice);
    return m.directionalAccuracy;
}

std::vector<StepComparison> Evaluator::comparePrices(
    const std::vector<double>& actual,
    const std::vector<double>& predicted,
    double baselinePrice,
    const std::vector<std::string>& dates
) {
    std::vector<StepComparison> comparisons;
    size_t n = std::min(actual.size(), predicted.size());
    if (n == 0) return comparisons;

    bool hasValidBaseline = isValidNumber(baselinePrice) && (baselinePrice > 0.0);
    double prevActual = hasValidBaseline ? baselinePrice : 0.0;
    double prevPred = hasValidBaseline ? baselinePrice : 0.0;
    bool hasPreviousStep = hasValidBaseline;

    comparisons.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        StepComparison step;
        step.step = static_cast<int>(i + 1);
        if (i < dates.size()) {
            step.date = dates[i];
        }

        step.actual = actual[i];
        step.predicted = predicted[i];

        if (isValidNumber(step.actual) && isValidNumber(step.predicted)) {
            step.absError = std::abs(step.actual - step.predicted);

            if (std::abs(step.actual) > 1e-12) {
                step.pctError = (step.absError / std::abs(step.actual)) * 100.0;
                step.isPctErrorValid = true;
            } else {
                step.pctError = 0.0;
                step.isPctErrorValid = false;
            }

            if (hasPreviousStep) {
                double actChange = step.actual - prevActual;
                double prdChange = step.predicted - prevPred;

                if ((actChange > 1e-9 && prdChange > 1e-9) ||
                    (actChange < -1e-9 && prdChange < -1e-9) ||
                    (std::abs(actChange) <= 1e-9 && std::abs(prdChange) <= 1e-9)) {
                    step.directionMatched = true;
                } else {
                    step.directionMatched = false;
                }
            } else {
                step.directionMatched = false;
            }

            prevActual = step.actual;
            prevPred = step.predicted;
            hasPreviousStep = true;
        } else {
            step.absError = 0.0;
            step.pctError = 0.0;
            step.isPctErrorValid = false;
            step.directionMatched = false;
        }

        comparisons.push_back(step);
    }

    return comparisons;
}

void Evaluator::printReport(const EvaluationMetrics& metrics, const ForecastResult& result) {
    printReport(
        metrics,
        result.actualPrices,
        result.predictedPrices,
        result.dates,
        result.dtwDistance,
        result.matchedHistoricalStartIndex,
        result.matchedHistoricalEndIndex
    );
}

void Evaluator::printReport(
    const EvaluationMetrics& metrics,
    const std::vector<double>& actual,
    const std::vector<double>& predicted,
    const std::vector<std::string>& dates,
    double dtwDistance,
    int matchedStart,
    int matchedEnd
) {
    (void)dates;
    std::cout << "\n========================================================\n";
    std::cout << "           STOCK PRICE FORECASTING EVALUATION           \n";
    std::cout << "========================================================\n";

    if (metrics.hasMismatchedLengths) {
        std::cout << "[Notice] Input size mismatch: Actual (" << metrics.actualSize 
                  << " points), Predicted (" << metrics.predictedSize << " points).\n";
    }

    if (metrics.skippedInvalidCount > 0) {
        std::cout << "[Notice] Skipped " << metrics.skippedInvalidCount 
                  << " invalid/non-finite data points (NaN or Inf).\n";
    }

    size_t n = std::min(actual.size(), predicted.size());

    if (n > 0) {
        std::cout << std::left 
                  << std::setw(8)  << "Step"
                  << std::setw(15) << "Actual ($)"
                  << std::setw(15) << "Predicted ($)"
                  << std::setw(15) << "Abs Error ($)"
                  << std::setw(12) << "Error (%)"
                  << "\n";
        std::cout << "--------------------------------------------------------\n";

        for (size_t i = 0; i < n; ++i) {
            double act = actual[i];
            double pred = predicted[i];

            if (!isValidNumber(act) || !isValidNumber(pred)) {
                std::cout << std::left
                          << std::setw(8)  << (i + 1)
                          << std::setw(15) << "INVALID"
                          << std::setw(15) << "INVALID"
                          << std::setw(15) << "N/A"
                          << std::setw(12) << "N/A"
                          << "\n";
                continue;
            }

            double err = std::abs(act - pred);

            std::cout << std::left
                      << std::setw(8)  << (i + 1)
                      << std::setw(15) << std::fixed << std::setprecision(2) << act
                      << std::setw(15) << std::fixed << std::setprecision(2) << pred
                      << std::setw(15) << std::fixed << std::setprecision(2) << err;

            if (std::abs(act) > 1e-12) {
                double pctErr = (err / std::abs(act)) * 100.0;
                std::cout << std::setw(12) << std::fixed << std::setprecision(2) << pctErr;
            } else {
                std::cout << std::setw(12) << "N/A (zero)";
            }
            std::cout << "\n";
        }
        std::cout << "--------------------------------------------------------\n";
    } else {
        std::cout << "No price observations available for step comparison.\n";
        std::cout << "--------------------------------------------------------\n";
    }

    std::cout << "\n[Performance Metrics Summary]\n";
    std::cout << "  - Number of Evaluated Periods : " << metrics.sampleCount << "\n";
    std::cout << "  - Mean Absolute Error (MAE)   : $" << std::fixed << std::setprecision(2) << metrics.mae << "\n";

    if (metrics.isMapeValid) {
        std::cout << "  - Mean Abs % Error (MAPE)     : " << std::fixed << std::setprecision(2) << metrics.mape << "%\n";
    } else {
        std::cout << "  - Mean Abs % Error (MAPE)     : 0.00% (no non-zero actuals)\n";
    }

    std::cout << "  - Root Mean Sq Error (RMSE)   : $" << std::fixed << std::setprecision(2) << metrics.rmse << "\n";
    std::cout << "  - Directional Accuracy        : " << std::fixed << std::setprecision(2) << metrics.directionalAccuracy << "%\n";

    if (matchedStart >= 0 && matchedEnd >= 0) {
        std::cout << "  - Best Matched Hist. Regime   : Index [" << matchedStart << " .. " << matchedEnd << "]\n";
    }
    if (dtwDistance > 0.0 || (matchedStart >= 0 && matchedEnd >= 0)) {
        std::cout << "  - Dynamic Warping Distance    : " << std::fixed << std::setprecision(4) << dtwDistance << "\n";
    }

    std::cout << "\n[Additional Error Diagnostics]\n";
    std::cout << "  - Minimum Absolute Error      : $" << std::fixed << std::setprecision(2) << metrics.minAbsError << "\n";
    std::cout << "  - Maximum Absolute Error      : $" << std::fixed << std::setprecision(2) << metrics.maxAbsError << "\n";

    std::string biasStr = "Neutral";
    if (metrics.meanSignedError > 1e-4) biasStr = "Overprediction";
    else if (metrics.meanSignedError < -1e-4) biasStr = "Underprediction";

    std::cout << "  - Forecast Bias (Mean Error)  : $" << std::fixed << std::setprecision(2) << metrics.meanSignedError
              << " (" << biasStr << ")\n";

    if (metrics.sampleCount > 0 && metrics.validMapeCount < metrics.sampleCount) {
        std::cout << "  - Zero Actual Prices Excluded : " 
                  << (metrics.sampleCount - metrics.validMapeCount) << " period(s)\n";
    }

    std::cout << "========================================================\n\n";
}
