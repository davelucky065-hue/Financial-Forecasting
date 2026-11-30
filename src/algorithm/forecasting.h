#ifndef FORECASTING_H
#define FORECASTING_H

#include "../data/stockdata.h"
#include <vector>
#include <utility>

/**
 * @brief Represents a single historical subsequence pattern match.
 */
struct TopKMatch {
    int startIndex;
    int endIndex;
    double distance;
    double weight;

    TopKMatch() : startIndex(-1), endIndex(-1), distance(0.0), weight(0.0) {}
    TopKMatch(int start, int end, double dist, double w = 0.0)
        : startIndex(start), endIndex(end), distance(dist), weight(w) {}
};

/**
 * @brief Dynamic Programming based Stock Price Forecaster.
 * 
 * Uses Dynamic Time Warping (DTW) and Subsequence Pattern Matching
 * implemented with Dynamic Programming to find historically analogous
 * market regimes and extrapolate future trends.
 */
class DPForecaster {
public:
    /**
     * @brief Constructor
     * @param windowSize Number of historical periods used as query pattern (M).
     * @param forecastHorizon Number of future steps to predict (H).
     * @param kNearest Number of top matching historical patterns to combine (K).
     */
    DPForecaster(int windowSize = 10, int forecastHorizon = 5, int kNearest = 3);

    /**
     * @brief Computes the Dynamic Time Warping (DTW) distance between two series using standard DP.
     * Recurrence: D(i, j) = cost(i, j) + min(D(i-1, j), D(i, j-1), D(i-1, j-1))
     * Time Complexity: O(M * N)
     * Space Complexity: O(M * N) (stores the full 2D table in lastDPTable)
     * Handles sequences of different lengths (M != N) and identical sequences.
     * @param s1 First time-series sequence (length M).
     * @param s2 Second time-series sequence (length N).
     * @return double Minimal warping distance.
     */
    double computeDTW(const std::vector<double>& s1, const std::vector<double>& s2);

    /**
     * @brief Computes the DTW distance between two series with optimized memory usage.
     * Uses a 2-row rolling buffer technique to eliminate the full 2D table allocation.
     * Time Complexity: O(M * N)
     * Space Complexity: O(min(M, N))
     * @param s1 First time-series sequence.
     * @param s2 Second time-series sequence.
     * @return double Minimal warping distance.
     */
    double computeDTWOptimized(const std::vector<double>& s1, const std::vector<double>& s2) const;

    /**
     * @brief Returns the 2D DP table generated from the latest DTW calculation (for DAA analysis).
     * @return const std::vector<std::vector<double>>& 2D DP cost matrix.
     */
    const std::vector<std::vector<double>>& getLastDPTable() const;

    /**
     * @brief Identifies the Top-K most similar historical subsequences compared to a query pattern.
     * Evaluates sliding candidate windows across historicalPrices using DTW distance.
     * Time Complexity: O((P - M) * M * N) where P = historicalPrices.size()
     * Space Complexity: O(min(M, N) + K)
     * @param historicalPrices Entire historical price series.
     * @param queryPattern Query pattern sequence (can be of any length >= 1).
     * @param k Number of top matches to return.
     * @return std::vector<TopKMatch> Top-K matching intervals sorted by ascending DTW distance.
     */
    std::vector<TopKMatch> findTopKMatches(
        const std::vector<double>& historicalPrices,
        const std::vector<double>& queryPattern,
        int k
    );

    /**
     * @brief Returns the list of Top-K matches identified in the latest forecast() run.
     * @return const std::vector<TopKMatch>& List of top matches with distances and weights.
     */
    const std::vector<TopKMatch>& getLastTopMatches() const;

    /**
     * @brief Forecasts future stock prices based on historical prices using DP pattern matching.
     * Extracts recent windowSize query pattern, searches historical candidates, selects Top-K
     * analog regimes, and projects weighted relative returns across forecastHorizon steps.
     * Time Complexity: O((P - M - H) * M^2 + K * log(K) + H * K)
     * Space Complexity: O(M + K + H)
     * @param historicalPrices Historical sequence of close prices.
     * @return ForecastResult Contains predicted prices, matched indices, and DTW distance.
     */
    ForecastResult forecast(const std::vector<double>& historicalPrices);

    /**
     * @brief Performs backtesting across a validation segment.
     * Evaluates model accuracy by reserving testSize points from the end of allPrices.
     * @param allPrices Entire series of closing prices.
     * @param testSize Number of data points to evaluate at the end of the series.
     * @return ForecastResult Comparison of actual vs predicted prices across the test set.
     */
    ForecastResult backtest(const std::vector<double>& allPrices, int testSize);

    // Getters and setters
    int getWindowSize() const { return windowSize; }
    void setWindowSize(int w) { windowSize = w; }
    int getForecastHorizon() const { return forecastHorizon; }
    void setForecastHorizon(int h) { forecastHorizon = h; }
    int getKNearest() const { return kNearest; }
    void setKNearest(int k) { kNearest = k; }

private:
    int windowSize;
    int forecastHorizon;
    int kNearest;
    std::vector<std::vector<double>> lastDPTable;
    std::vector<TopKMatch> lastTopMatches;

    // Normalizes a sequence to zero-mean and unit variance (Z-score) for scale-invariant pattern matching
    std::vector<double> zNormalize(const std::vector<double>& seq) const;
};

#endif // FORECASTING_H
