#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
#include <vector>
#include <string>
#include <cstdio>
#include <numeric>
#include "../src/data/datareader.h"
#include "../src/algorithm/forecasting.h"
#include "../src/evaluation/evaluation.h"

// Helper to write temporary files
void createTempCSV(const std::string& filename, const std::string& content) {
    std::ofstream out(filename);
    out << content;
    out.close();
}

// -------------------------------------------------------------
// Existing Algorithms & Model Unit Tests
// -------------------------------------------------------------
void testDTWIdentity() {
    DPForecaster forecaster;
    std::vector<double> seq1 = {10.0, 12.0, 15.0, 14.0, 16.0};
    std::vector<double> seq2 = {10.0, 12.0, 15.0, 14.0, 16.0};

    double distance = forecaster.computeDTW(seq1, seq2);
    assert(std::abs(distance - 0.0) < 1e-6);

    double distanceOpt = forecaster.computeDTWOptimized(seq1, seq2);
    assert(std::abs(distanceOpt - 0.0) < 1e-6);

    std::cout << "[PASS] testDTWIdentity (identical sequences have DTW distance 0)\n";
}

void testDTWSymmetryAndCost() {
    DPForecaster forecaster;
    std::vector<double> seq1 = {1.0, 2.0, 3.0};
    std::vector<double> seq2 = {2.0, 3.0, 4.0};

    double d1 = forecaster.computeDTW(seq1, seq2);
    double d2 = forecaster.computeDTW(seq2, seq1);

    assert(std::abs(d1 - d2) < 1e-6);
    assert(d1 > 0.0);

    double dOpt1 = forecaster.computeDTWOptimized(seq1, seq2);
    double dOpt2 = forecaster.computeDTWOptimized(seq2, seq1);
    assert(std::abs(dOpt1 - d1) < 1e-6);
    assert(std::abs(dOpt2 - d2) < 1e-6);

    std::cout << "[PASS] testDTWSymmetryAndCost (symmetric distance)\n";
}

void testEvaluationMetrics() {
    std::vector<double> actual = {100.0, 105.0, 110.0};
    std::vector<double> predicted = {102.0, 103.0, 112.0};

    EvaluationMetrics metrics = Evaluator::calculateMetrics(actual, predicted, 98.0);

    assert(std::abs(metrics.mae - 2.0) < 1e-4);
    assert(metrics.mape > 0.0);
    assert(metrics.rmse > 0.0);
    std::cout << "[PASS] testEvaluationMetrics (MAE, MAPE, RMSE accuracy)\n";
}

void testEvaluationMAE() {
    std::vector<double> actual = {100.0, 105.0, 110.0, 115.0};
    std::vector<double> predicted = {102.0, 103.0, 112.0, 115.0};

    // Errors: |100-102|=2, |105-103|=2, |110-112|=2, |115-115|=0
    // MAE = (2 + 2 + 2 + 0) / 4 = 1.5
    double mae = Evaluator::calculateMAE(actual, predicted);
    assert(std::abs(mae - 1.5) < 1e-6);

    EvaluationMetrics m = Evaluator::calculateMetrics(actual, predicted);
    assert(std::abs(m.mae - 1.5) < 1e-6);
    assert(std::abs(m.minAbsError - 0.0) < 1e-6);
    assert(std::abs(m.maxAbsError - 2.0) < 1e-6);

    std::cout << "[PASS] testEvaluationMAE (exact hand-calculated MAE = 1.50)\n";
}

void testEvaluationMAPEZeroExclusion() {
    // Zero actual value at index 0 must be safely excluded from MAPE calculation
    std::vector<double> actual = {0.0, 100.0, 200.0};
    std::vector<double> predicted = {5.0, 105.0, 190.0};

    EvaluationMetrics metrics = Evaluator::calculateMetrics(actual, predicted, 0.0);

    // Valid points for MAPE:
    // index 1: |100 - 105| / 100 * 100% = 5.0%
    // index 2: |200 - 190| / 200 * 100% = 5.0%
    // Average MAPE over valid non-zero actuals = (5.0 + 5.0) / 2 = 5.0%
    assert(metrics.validMapeCount == 2);
    assert(metrics.isMapeValid == true);
    assert(std::abs(metrics.mape - 5.0) < 1e-6);

    // Test all-zero actual values case: must not divide by zero or crash
    std::vector<double> allZeroActual = {0.0, 0.0};
    std::vector<double> anyPredicted = {10.0, 20.0};

    EvaluationMetrics zeroMetrics = Evaluator::calculateMetrics(allZeroActual, anyPredicted, 0.0);
    assert(zeroMetrics.validMapeCount == 0);
    assert(zeroMetrics.isMapeValid == false);
    assert(zeroMetrics.mape == 0.0);

    std::cout << "[PASS] testEvaluationMAPEZeroExclusion (zero actual excluded safely, no division by zero)\n";
}

void testEvaluationRMSEAndMSE() {
    std::vector<double> actual = {10.0, 20.0};
    std::vector<double> predicted = {12.0, 24.0};

    // Errors: (10-12)^2 = 4, (20-24)^2 = 16
    // MSE = (4 + 16) / 2 = 10.0
    // RMSE = sqrt(10.0) = 3.16227766...
    double mse = Evaluator::calculateMSE(actual, predicted);
    double rmse = Evaluator::calculateRMSE(actual, predicted);

    assert(std::abs(mse - 10.0) < 1e-6);
    assert(std::abs(rmse - std::sqrt(10.0)) < 1e-6);

    EvaluationMetrics m = Evaluator::calculateMetrics(actual, predicted);
    assert(std::abs(m.mse - 10.0) < 1e-6);
    assert(std::abs(m.rmse - std::sqrt(10.0)) < 1e-6);

    std::cout << "[PASS] testEvaluationRMSEAndMSE (exact MSE = 10.0, RMSE = sqrt(10))\n";
}

void testEvaluationDirectionalAccuracyWithBaseline() {
    double baseline = 100.0;
    std::vector<double> actual = {105.0, 102.0, 108.0};
    // Actual movements:
    // Step 1: 105 - 100 = +5 (Up)
    // Step 2: 102 - 105 = -3 (Down)
    // Step 3: 108 - 102 = +6 (Up)

    // Predicted movements (3/3 matches):
    // Step 1: 103 - 100 = +3 (Up) -> Match
    // Step 2: 101 - 103 = -2 (Down) -> Match
    // Step 3: 109 - 101 = +8 (Up) -> Match
    std::vector<double> predictedAllMatch = {103.0, 101.0, 109.0};
    EvaluationMetrics m1 = Evaluator::calculateMetrics(actual, predictedAllMatch, baseline);
    assert(std::abs(m1.directionalAccuracy - 100.0) < 1e-6);

    // Predicted with 1 mismatch out of 3:
    // Step 2: 104 - 103 = +1 (Up) -> Mismatch (actual is Down)
    std::vector<double> predictedOneMismatch = {103.0, 104.0, 109.0};
    EvaluationMetrics m2 = Evaluator::calculateMetrics(actual, predictedOneMismatch, baseline);
    // 2 matches / 3 steps = 66.6667%
    assert(std::abs(m2.directionalAccuracy - (2.0 / 3.0 * 100.0)) < 1e-4);

    std::cout << "[PASS] testEvaluationDirectionalAccuracyWithBaseline (accurate directional scoring with baseline)\n";
}

void testEvaluationDirectionalAccuracyWithoutBaseline() {
    // When no baseline is provided, step 0 cannot be evaluated for direction
    // Direction is evaluated over steps 1..N-1
    std::vector<double> actual = {100.0, 105.0, 102.0};
    // Step 1: 105 - 100 = +5 (Up)
    // Step 2: 102 - 105 = -3 (Down)

    std::vector<double> predicted = {100.0, 103.0, 101.0};
    // Step 1: 103 - 100 = +3 (Up) -> Match
    // Step 2: 101 - 103 = -2 (Down) -> Match

    EvaluationMetrics m = Evaluator::calculateMetrics(actual, predicted, 0.0);
    // 2 evaluated steps, 2 matches = 100%
    assert(std::abs(m.directionalAccuracy - 100.0) < 1e-6);

    std::cout << "[PASS] testEvaluationDirectionalAccuracyWithoutBaseline (handles missing baseline safely)\n";
}

void testEvaluationEmptyAndMismatchedInputs() {
    // 1. Both empty
    std::vector<double> empty1;
    std::vector<double> empty2;
    EvaluationMetrics mEmpty = Evaluator::calculateMetrics(empty1, empty2);
    assert(mEmpty.sampleCount == 0);
    assert(mEmpty.mae == 0.0);
    assert(mEmpty.rmse == 0.0);
    assert(mEmpty.mape == 0.0);
    assert(mEmpty.directionalAccuracy == 0.0);

    // 2. One empty
    std::vector<double> populated = {100.0, 105.0};
    EvaluationMetrics mOneEmpty = Evaluator::calculateMetrics(populated, empty1);
    assert(mOneEmpty.sampleCount == 0);

    // 3. Mismatched lengths: actual size 4, predicted size 2
    std::vector<double> actual4 = {100.0, 102.0, 104.0, 106.0};
    std::vector<double> pred2 = {100.5, 101.5};
    EvaluationMetrics mMismatch = Evaluator::calculateMetrics(actual4, pred2);

    assert(mMismatch.hasMismatchedLengths == true);
    assert(mMismatch.sampleCount == 2);
    // Evaluates first 2 points: |100-100.5|=0.5, |102-101.5|=0.5. MAE = 0.5
    assert(std::abs(mMismatch.mae - 0.5) < 1e-6);

    std::cout << "[PASS] testEvaluationEmptyAndMismatchedInputs (handles empty & mismatched sizes gracefully)\n";
}

void testEvaluationNaNAndInfHandling() {
    double nanVal = std::numeric_limits<double>::quiet_NaN();
    double infVal = std::numeric_limits<double>::infinity();

    std::vector<double> actual = {100.0, nanVal, 105.0, 110.0, 120.0};
    std::vector<double> predicted = {102.0, 101.0, infVal, 112.0, nanVal};

    // Index 0: (100.0, 102.0) -> Valid, error = 2.0
    // Index 1: (NaN, 101.0)   -> Invalid, skipped
    // Index 2: (105.0, Inf)   -> Invalid, skipped
    // Index 3: (110.0, 112.0) -> Valid, error = 2.0
    // Index 4: (120.0, NaN)   -> Invalid, skipped

    EvaluationMetrics m = Evaluator::calculateMetrics(actual, predicted, 98.0);

    assert(m.sampleCount == 2);
    assert(m.skippedInvalidCount == 3);
    assert(std::abs(m.mae - 2.0) < 1e-6);
    assert(!std::isnan(m.mae));
    assert(!std::isinf(m.mae));
    assert(!std::isnan(m.rmse));
    assert(!std::isinf(m.rmse));

    std::cout << "[PASS] testEvaluationNaNAndInfHandling (filters non-finite NaN/Inf values without crashing)\n";
}

void testPriceComparisonStructure() {
    std::vector<double> actual = {100.0, 105.0};
    std::vector<double> predicted = {102.0, 104.0};
    std::vector<std::string> dates = {"2024-01-01", "2024-01-02"};

    std::vector<StepComparison> steps = Evaluator::comparePrices(actual, predicted, 98.0, dates);

    assert(steps.size() == 2);
    assert(steps[0].step == 1);
    assert(steps[0].date == "2024-01-01");
    assert(std::abs(steps[0].actual - 100.0) < 1e-6);
    assert(std::abs(steps[0].predicted - 102.0) < 1e-6);
    assert(std::abs(steps[0].absError - 2.0) < 1e-6);
    assert(steps[0].isPctErrorValid == true);
    assert(steps[0].directionMatched == true); // 100>98 (up) and 102>98 (up)

    assert(steps[1].step == 2);
    assert(steps[1].date == "2024-01-02");
    assert(std::abs(steps[1].absError - 1.0) < 1e-6);

    std::cout << "[PASS] testPriceComparisonStructure (step-by-step price comparison verified)\n";
}

// -------------------------------------------------------------
// New DTW Forecasting & Pattern Matching Unit Tests
// -------------------------------------------------------------

/**
 * @brief Test Requirement: Test sequences with different lengths.
 */
void testDTWDifferentLengths() {
    DPForecaster forecaster;

    // Test 1: seq1 length 3, seq2 length 5 (stretching / temporal warping)
    std::vector<double> seq1 = {10.0, 20.0, 30.0};
    std::vector<double> seq2 = {10.0, 15.0, 20.0, 25.0, 30.0};

    double dist1 = forecaster.computeDTW(seq1, seq2);
    double dist2 = forecaster.computeDTW(seq2, seq1);
    double distOpt1 = forecaster.computeDTWOptimized(seq1, seq2);
    double distOpt2 = forecaster.computeDTWOptimized(seq2, seq1);

    // Warping distance must be positive, finite, and symmetric
    assert(dist1 >= 0.0);
    assert(!std::isinf(dist1));
    assert(!std::isnan(dist1));
    assert(std::abs(dist1 - dist2) < 1e-6);
    assert(std::abs(dist1 - distOpt1) < 1e-6);
    assert(std::abs(dist2 - distOpt2) < 1e-6);

    // Check table dimensions in lastDPTable: (3+1) x (5+1)
    const auto& table = forecaster.getLastDPTable();
    assert(table.size() == seq2.size() + 1); // latest call was computeDTW(seq2, seq1)
    assert(table[0].size() == seq1.size() + 1);

    // Test 2: seqA length 4, seqB length 8
    std::vector<double> seqA = {1.0, 3.0, 2.0, 4.0};
    std::vector<double> seqB = {1.0, 1.5, 2.5, 3.0, 2.8, 2.2, 3.5, 4.0};

    double distAB = forecaster.computeDTW(seqA, seqB);
    double distBA = forecaster.computeDTW(seqB, seqA);
    double distOptAB = forecaster.computeDTWOptimized(seqA, seqB);

    assert(distAB >= 0.0);
    assert(std::abs(distAB - distBA) < 1e-6);
    assert(std::abs(distAB - distOptAB) < 1e-6);

    std::cout << "[PASS] testDTWDifferentLengths (correctly handled sequences of varying lengths)\n";
}

/**
 * @brief Test Requirement: Test sequences with similar and different price patterns.
 */
void testDTWSimilarVsDifferentPatterns() {
    DPForecaster forecaster;

    // Upward trend query pattern
    std::vector<double> query = {100.0, 102.0, 105.0, 108.0, 112.0};

    // Similar pattern: similar upward trajectory with minor shifts
    std::vector<double> similarPattern = {101.0, 102.5, 104.5, 109.0, 113.0};

    // Different pattern: downward trajectory
    std::vector<double> differentPattern = {115.0, 111.0, 107.0, 103.0, 99.0};

    // Completely flat pattern
    std::vector<double> flatPattern = {100.0, 100.0, 100.0, 100.0, 100.0};

    double distSimilar = forecaster.computeDTW(query, similarPattern);
    double distDifferent = forecaster.computeDTW(query, differentPattern);
    double distFlat = forecaster.computeDTW(query, flatPattern);

    // The similar pattern must have a significantly smaller DTW distance than the inverse trend
    assert(distSimilar < distDifferent);
    assert(distSimilar < distFlat);

    std::cout << "[PASS] testDTWSimilarVsDifferentPatterns (similar patterns have lower DTW distance)\n";
}

/**
 * @brief Test Requirement: Verify that 5-day stock-price predictions are generated correctly.
 */
void testForecastFiveDayPrediction() {
    DataReader reader;
    std::vector<StockRecord> records = reader.readCSV("data/sample_stock_data.csv");
    assert(records.size() >= 20);

    std::vector<double> prices = DataReader::extractClosePrices(records);

    int windowSize = 10;
    int forecastHorizon = 5;
    int kNearest = 3;

    DPForecaster forecaster(windowSize, forecastHorizon, kNearest);
    ForecastResult result = forecaster.forecast(prices);

    // Must generate exactly 5-day future price projections
    assert(static_cast<int>(result.predictedPrices.size()) == forecastHorizon);
    assert(result.dtwDistance >= 0.0);
    assert(result.matchedHistoricalStartIndex >= 0);
    assert(result.matchedHistoricalEndIndex >= result.matchedHistoricalStartIndex);
    assert(result.matchedHistoricalEndIndex - result.matchedHistoricalStartIndex + 1 == windowSize);

    // Check that all predicted prices are positive, valid, and realistic (within 50% of latest price)
    double latestPrice = prices.back();
    for (double pred : result.predictedPrices) {
        assert(pred > 0.0);
        assert(!std::isnan(pred));
        assert(!std::isinf(pred));
        assert(pred > latestPrice * 0.5 && pred < latestPrice * 1.5);
    }

    // Verify Top-K matches list
    const auto& topMatches = forecaster.getLastTopMatches();
    assert(static_cast<int>(topMatches.size()) == kNearest);

    double totalWeight = 0.0;
    for (size_t i = 0; i < topMatches.size(); ++i) {
        assert(topMatches[i].distance >= 0.0);
        assert(topMatches[i].weight > 0.0);
        totalWeight += topMatches[i].weight;

        // Matches must be ordered by ascending distance
        if (i > 0) {
            assert(topMatches[i].distance >= topMatches[i - 1].distance);
        }
    }
    assert(std::abs(totalWeight - 1.0) < 1e-6);

    std::cout << "[PASS] testForecastFiveDayPrediction (generated valid 5-day projections and Top-K weighting)\n";
}

/**
 * @brief Test Requirement: Check edge cases, including insufficient historical data.
 */
void testForecastEdgeCases() {
    DPForecaster forecaster(10, 5, 3);

    // Edge Case 1: Insufficient data points (< windowSize + forecastHorizon = 15)
    std::vector<double> shortPrices = {100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0};
    ForecastResult resShort = forecaster.forecast(shortPrices);
    assert(resShort.predictedPrices.empty());

    // Edge Case 2: Completely empty price series
    std::vector<double> emptyPrices;
    ForecastResult resEmpty = forecaster.forecast(emptyPrices);
    assert(resEmpty.predictedPrices.empty());

    // Edge Case 3: Invalid parameters (negative / zero window or horizon)
    DPForecaster invalidForecaster(0, 5, 3);
    std::vector<double> normalPrices(30, 100.0);
    for (size_t i = 0; i < normalPrices.size(); ++i) normalPrices[i] += i;
    ForecastResult resInvalid = invalidForecaster.forecast(normalPrices);
    assert(resInvalid.predictedPrices.empty());

    // Edge Case 4: Zero variance / constant prices (e.g. constant 120.0 for 25 days)
    std::vector<double> constantPrices(25, 120.0);
    DPForecaster constForecaster(10, 5, 3);
    ForecastResult resConst = constForecaster.forecast(constantPrices);
    assert(resConst.predictedPrices.size() == 5);
    for (double p : resConst.predictedPrices) {
        assert(std::abs(p - 120.0) < 1e-4);
    }

    // Edge Case 5: Exact boundary size (totalPoints == windowSize + forecastHorizon = 15)
    std::vector<double> exactPrices(15);
    for (size_t i = 0; i < 15; ++i) exactPrices[i] = 50.0 + i * 2.0;
    ForecastResult resExact = constForecaster.forecast(exactPrices);
    assert(resExact.predictedPrices.size() == 5);
    assert(resExact.matchedHistoricalStartIndex == 0);
    assert(resExact.matchedHistoricalEndIndex == 9);

    std::cout << "[PASS] testForecastEdgeCases (safely handled insufficient data and edge boundaries)\n";
}

/**
 * @brief Test Requirement: Verify memory optimization matches standard DTW calculation.
 */
void testDTWMemoryOptimization() {
    DPForecaster forecaster;

    // Test across various sequence configurations
    std::vector<std::vector<double>> testPairs = {
        {1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
        {1.5, 2.5, 2.8, 3.9, 5.1},
        {10.0, 12.0, 11.0, 14.0, 13.0, 16.0, 15.0, 18.0},
        {9.0, 10.5, 13.0, 14.5, 16.2}
    };

    for (size_t i = 0; i < testPairs.size(); ++i) {
        for (size_t j = 0; j < testPairs.size(); ++j) {
            double standardDist = forecaster.computeDTW(testPairs[i], testPairs[j]);
            double optimizedDist = forecaster.computeDTWOptimized(testPairs[i], testPairs[j]);
            assert(std::abs(standardDist - optimizedDist) < 1e-9);
        }
    }

    std::cout << "[PASS] testDTWMemoryOptimization (O(min(N,M)) memory method matches full 2D DTW)\n";
}

/**
 * @brief Test Requirement: Verify direct findTopKMatches function.
 */
void testFindTopKMatches() {
    DPForecaster forecaster(5, 3, 2);
    std::vector<double> series = {
        10.0, 11.0, 12.0, 13.0, 14.0,  // Uptrend 1 (idx 0..4)
        20.0, 18.0, 16.0, 14.0, 12.0,  // Downtrend (idx 5..9)
        10.5, 11.2, 12.1, 13.3, 14.2,  // Uptrend 2 (idx 10..14)
        30.0, 30.0, 30.0, 30.0, 30.0   // Flat (idx 15..19)
    };

    std::vector<double> query = {10.2, 11.1, 12.0, 13.1, 14.0}; // Close to uptrends

    std::vector<TopKMatch> matches = forecaster.findTopKMatches(series, query, 2);
    assert(matches.size() == 2);
    assert(matches[0].distance <= matches[1].distance);
    assert(matches[0].startIndex == 0 || matches[0].startIndex == 10);
    assert(matches[1].startIndex == 0 || matches[1].startIndex == 10);
    assert(std::abs(matches[0].weight + matches[1].weight - 1.0) < 1e-6);

    std::cout << "[PASS] testFindTopKMatches (accurately identified Top-K similar patterns)\n";
}

// -------------------------------------------------------------
// CSV Validation Unit Tests
// -------------------------------------------------------------

void testValidCSVFile() {
    DataReader reader;
    std::vector<StockRecord> records = reader.readCSV("data/sample_stock_data.csv");
    assert(!records.empty());
    assert(records.size() == 60);
    assert(reader.getErrors().empty());
    for (const auto& r : records) {
        assert(r.isValid());
        assert(r.closePrice > 0.0);
        assert(!r.date.empty());
    }

    const std::string tempFile = "temp_valid_test.csv";
    std::string csvContent =
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-02,150.0,155.0,149.0,154.0,1000000\n"
        "2024-01-03,154.0,158.0,153.0,157.5,1200000\n"
        "2024-01-04,157.0,160.0,156.0,159.0,1100000\n";
    createTempCSV(tempFile, csvContent);

    DataReader customReader;
    std::vector<StockRecord> customRecords = customReader.readCSV(tempFile);
    std::remove(tempFile.c_str());

    assert(customRecords.size() == 3);
    assert(customRecords[0].date == "2024-01-02");
    assert(customRecords[0].closePrice == 154.0);
    assert(customRecords[1].date == "2024-01-03");
    assert(customRecords[1].closePrice == 157.5);
    assert(customRecords[2].date == "2024-01-04");
    assert(customRecords[2].closePrice == 159.0);
    assert(customReader.getErrors().empty());

    std::cout << "[PASS] testValidCSVFile (successfully loaded and verified valid CSV records)\n";
}

void testMissingCSVFile() {
    DataReader reader;
    const std::string missingFile = "data/non_existent_file_12345.csv";
    std::vector<StockRecord> records = reader.readCSV(missingFile);

    assert(records.empty());
    assert(!reader.getErrors().empty());
    bool foundMissingMessage = false;
    for (const auto& err : reader.getErrors()) {
        if (err.find("Unable to open data file") != std::string::npos) {
            foundMissingMessage = true;
            break;
        }
    }
    assert(foundMissingMessage);

    std::cout << "[PASS] testMissingCSVFile (handled missing file gracefully without crashing)\n";
}

void testInvalidDateFormats() {
    std::string reason;
    assert(DataReader::isValidDate("2024-01-15", &reason) == true);
    assert(DataReader::isValidDate("2024-02-29", &reason) == true);
    assert(DataReader::isValidDate("2023-02-29", &reason) == false);
    assert(DataReader::isValidDate("2024-04-31", &reason) == false);
    assert(DataReader::isValidDate("2024-13-01", &reason) == false);
    assert(DataReader::isValidDate("2024-00-10", &reason) == false);
    assert(DataReader::isValidDate("01-02-2024", &reason) == false);
    assert(DataReader::isValidDate("2024/01/02", &reason) == false);
    assert(DataReader::isValidDate("2024-1-2", &reason) == false);
    assert(DataReader::isValidDate("invalid-date", &reason) == false);

    const std::string tempFile = "temp_invalid_dates.csv";
    std::string csvContent =
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-02,150.0,155.0,149.0,152.0,1000000\n"
        "2024/01/03,151.0,156.0,150.0,153.0,1000000\n"
        "04-01-2024,152.0,157.0,151.0,154.0,1000000\n"
        "2024-02-30,153.0,158.0,152.0,155.0,1000000\n"
        "2024-13-01,154.0,159.0,153.0,156.0,1000000\n"
        "not-a-date,155.0,160.0,154.0,157.0,1000000\n"
        "2024-01-08,156.0,161.0,155.0,158.0,1000000\n";
    createTempCSV(tempFile, csvContent);

    DataReader reader;
    std::vector<StockRecord> records = reader.readCSV(tempFile);
    std::remove(tempFile.c_str());

    assert(records.size() == 2);
    assert(records[0].date == "2024-01-02");
    assert(records[1].date == "2024-01-08");
    assert(reader.getErrors().size() == 5);
    for (const auto& err : reader.getErrors()) {
        assert(err.find("invalid date format") != std::string::npos);
    }

    std::cout << "[PASS] testInvalidDateFormats (filtered out all invalid dates and reported errors)\n";
}

void testNegativeAndNonNumericPrices() {
    double val = 0.0;
    std::string reason;
    assert(DataReader::parsePositivePrice("150.25", val, &reason) == true && std::abs(val - 150.25) < 1e-6);
    assert(DataReader::parsePositivePrice("0.01", val, &reason) == true && std::abs(val - 0.01) < 1e-6);
    assert(DataReader::parsePositivePrice("-10.5", val, &reason) == false);
    assert(DataReader::parsePositivePrice("0.0", val, &reason) == false);
    assert(DataReader::parsePositivePrice("-0.0", val, &reason) == false);
    assert(DataReader::parsePositivePrice("abc", val, &reason) == false);
    assert(DataReader::parsePositivePrice("$150", val, &reason) == false);
    assert(DataReader::parsePositivePrice("150.5.5", val, &reason) == false);
    assert(DataReader::parsePositivePrice("150abc", val, &reason) == false);

    const std::string tempFile = "temp_invalid_prices.csv";
    std::string csvContent =
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-02,150.0,155.0,149.0,152.0,1000000\n"
        "2024-01-03,151.0,156.0,150.0,-153.0,1000000\n"
        "2024-01-04,152.0,157.0,151.0,0.0,1000000\n"
        "2024-01-05,153.0,158.0,152.0,N/A,1000000\n"
        "2024-01-06,154.0,159.0,153.0,$155.00,1000000\n"
        "2024-01-07,-150.0,160.0,154.0,156.0,1000000\n"
        "2024-01-08,155.0,140.0,150.0,157.0,1000000\n"
        "2024-01-09,157.0,162.0,156.0,159.0,1000000\n";
    createTempCSV(tempFile, csvContent);

    DataReader reader;
    std::vector<StockRecord> records = reader.readCSV(tempFile);
    std::remove(tempFile.c_str());

    assert(records.size() == 2);
    assert(records[0].date == "2024-01-02");
    assert(records[0].closePrice == 152.0);
    assert(records[1].date == "2024-01-09");
    assert(records[1].closePrice == 159.0);
    assert(reader.getErrors().size() == 6);

    std::cout << "[PASS] testNegativeAndNonNumericPrices (rejected negative and non-numeric prices)\n";
}

void testMissingValuesAndEmptyRows() {
    const std::string tempFile = "temp_missing_empty.csv";
    std::string csvContent =
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-02,150.0,155.0,149.0,152.0,1000000\n"
        "\n"
        "   \t  \r\n"
        ",,,,,\n"
        ",151.0,156.0,150.0,153.0,1000000\n"
        "2024-01-05,152.0,157.0,151.0,,1000000\n"
        "2024-01-06,153.0\n"
        "2024-01-07,154.0,159.0,153.0,156.0,1000000\n";
    createTempCSV(tempFile, csvContent);

    DataReader reader;
    std::vector<StockRecord> records = reader.readCSV(tempFile);
    std::remove(tempFile.c_str());

    assert(records.size() == 2);
    assert(records[0].date == "2024-01-02");
    assert(records[1].date == "2024-01-07");
    assert(reader.getWarnings().size() >= 3);
    for (const auto& w : reader.getWarnings()) {
        assert(w.find("empty row") != std::string::npos);
    }
    assert(reader.getErrors().size() == 3);

    std::cout << "[PASS] testMissingValuesAndEmptyRows (handled empty rows and missing fields cleanly)\n";
}

void testMissingRequiredHeaders() {
    const std::string tempNoClose = "temp_no_close.csv";
    createTempCSV(tempNoClose,
        "Date,Open,High,Low,Volume\n"
        "2024-01-02,150.0,155.0,149.0,1000000\n");

    DataReader reader1;
    std::vector<StockRecord> rec1 = reader1.readCSV(tempNoClose);
    std::remove(tempNoClose.c_str());
    assert(rec1.empty());
    assert(!reader1.getErrors().empty());
    assert(reader1.getErrors()[0].find("Closing Price (Close)") != std::string::npos);

    const std::string tempNoDate = "temp_no_date.csv";
    createTempCSV(tempNoDate,
        "Open,High,Low,Close,Volume\n"
        "150.0,155.0,149.0,152.0,1000000\n");

    DataReader reader2;
    std::vector<StockRecord> rec2 = reader2.readCSV(tempNoDate);
    std::remove(tempNoDate.c_str());
    assert(rec2.empty());
    assert(!reader2.getErrors().empty());
    assert(reader2.getErrors()[0].find("Date") != std::string::npos);

    std::cout << "[PASS] testMissingRequiredHeaders (rejected CSVs with missing required header columns)\n";
}

void testPreventInvalidRecordsEnteringForecasting() {
    const std::string mixedFile = "temp_mixed_forecasting.csv";
    std::string csvContent =
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-01,100.0,102.0,99.0,101.0,1000\n"
        "invalid-date,101.0,103.0,100.0,102.0,1000\n"
        "2024-01-03,102.0,104.0,101.0,-999.0,1000\n"
        ",,,,\n"
        "2024-01-04,103.0,105.0,102.0,104.0,1000\n"
        "2024-01-05,104.0,106.0,103.0,105.0,1000\n"
        "2024-01-06,105.0,107.0,104.0,106.0,1000\n"
        "2024-01-07,106.0,108.0,105.0,107.0,1000\n"
        "2024-01-08,107.0,109.0,106.0,108.0,1000\n"
        "2024-01-09,108.0,110.0,107.0,109.0,1000\n"
        "2024-01-10,109.0,111.0,108.0,110.0,1000\n"
        "2024-01-11,110.0,112.0,109.0,111.0,1000\n"
        "2024-01-12,111.0,113.0,110.0,112.0,1000\n"
        "2024-01-13,112.0,114.0,111.0,113.0,1000\n"
        "2024-01-14,113.0,115.0,112.0,114.0,1000\n"
        "2024-01-15,114.0,116.0,113.0,115.0,1000\n";
    createTempCSV(mixedFile, csvContent);

    DataReader reader;
    std::vector<StockRecord> records = reader.readCSV(mixedFile);
    std::remove(mixedFile.c_str());

    assert(records.size() == 13);

    std::vector<double> closePrices = DataReader::extractClosePrices(records);
    assert(closePrices.size() == 13);

    for (double p : closePrices) {
        assert(p > 0.0);
        assert(!std::isnan(p));
        assert(!std::isinf(p));
    }

    DPForecaster forecaster(5, 2, 1);
    ForecastResult result = forecaster.forecast(closePrices);

    assert(result.predictedPrices.size() == 2);
    for (double pred : result.predictedPrices) {
        assert(pred > 0.0);
        assert(!std::isnan(pred));
        assert(!std::isinf(pred));
    }

    std::cout << "[PASS] testPreventInvalidRecordsEnteringForecasting (forecasting ran safely with clean data)\n";
}

int main() {
    std::cout << "========================================================\n";
    std::cout << "      RUNNING COMPREHENSIVE STOCK PREDICTOR TESTS       \n";
    std::cout << "========================================================\n";

    // Original & Core DTW algorithm tests
    testDTWIdentity();
    testDTWSymmetryAndCost();
    testEvaluationMetrics();

    // New DTW Forecasting & Pattern Matching Unit Tests
    testDTWDifferentLengths();
    testDTWSimilarVsDifferentPatterns();
    testForecastFiveDayPrediction();
    testForecastEdgeCases();
    testDTWMemoryOptimization();
    testFindTopKMatches();

    // Comprehensive Evaluation Metrics Tests
    testEvaluationMAE();
    testEvaluationMAPEZeroExclusion();
    testEvaluationRMSEAndMSE();
    testEvaluationDirectionalAccuracyWithBaseline();
    testEvaluationDirectionalAccuracyWithoutBaseline();
    testEvaluationEmptyAndMismatchedInputs();
    testEvaluationNaNAndInfHandling();
    testPriceComparisonStructure();

    // Required CSV validation tests
    testValidCSVFile();
    testMissingCSVFile();
    testInvalidDateFormats();
    testNegativeAndNonNumericPrices();
    testMissingValuesAndEmptyRows();
    testMissingRequiredHeaders();
    testPreventInvalidRecordsEnteringForecasting();

    std::cout << "========================================================\n";
    std::cout << "      ALL UNIT AND VALIDATION TESTS PASSED (24/24)!     \n";
    std::cout << "========================================================\n";
    return 0;
}
