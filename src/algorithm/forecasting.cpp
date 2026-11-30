#include "forecasting.h"
#include <cmath>
#include <limits>
#include <algorithm>
#include <iostream>
#include <numeric>

DPForecaster::DPForecaster(int windowSize, int forecastHorizon, int kNearest)
    : windowSize(windowSize), forecastHorizon(forecastHorizon), kNearest(kNearest) {}

std::vector<double> DPForecaster::zNormalize(const std::vector<double>& seq) const {
    if (seq.empty()) return {};

    double sum = std::accumulate(seq.begin(), seq.end(), 0.0);
    double mean = sum / seq.size();

    double sqDiffSum = 0.0;
    for (double v : seq) {
        sqDiffSum += (v - mean) * (v - mean);
    }
    double stdDev = std::sqrt(sqDiffSum / seq.size());

    // If series is constant, return zeros (zero variance / flat regime)
    if (stdDev < 1e-8) {
        return std::vector<double>(seq.size(), 0.0);
    }

    std::vector<double> normalized(seq.size());
    for (size_t i = 0; i < seq.size(); ++i) {
        normalized[i] = (seq[i] - mean) / stdDev;
    }
    return normalized;
}

double DPForecaster::computeDTW(const std::vector<double>& s1, const std::vector<double>& s2) {
    int n = static_cast<int>(s1.size());
    int m = static_cast<int>(s2.size());

    if (n == 0 && m == 0) {
        lastDPTable.assign(1, std::vector<double>(1, 0.0));
        return 0.0;
    }
    if (n == 0 || m == 0) {
        lastDPTable.clear();
        return std::numeric_limits<double>::infinity();
    }

    const double INF = std::numeric_limits<double>::infinity();

    // Reuse existing 2D vector outer size to minimize heap allocations
    if (lastDPTable.size() != static_cast<size_t>(n + 1)) {
        lastDPTable.resize(n + 1);
    }
    for (int i = 0; i <= n; ++i) {
        lastDPTable[i].assign(m + 1, INF);
    }
    lastDPTable[0][0] = 0.0;

    for (int i = 1; i <= n; ++i) {
        double val1 = s1[i - 1];
        for (int j = 1; j <= m; ++j) {
            double cost = std::abs(val1 - s2[j - 1]);
            double minPrev = std::min({
                lastDPTable[i - 1][j],     // insertion (warping query)
                lastDPTable[i][j - 1],     // deletion (warping target)
                lastDPTable[i - 1][j - 1]  // match (diagonal)
            });

            lastDPTable[i][j] = cost + minPrev;
        }
    }

    return lastDPTable[n][m];
}

double DPForecaster::computeDTWOptimized(const std::vector<double>& s1, const std::vector<double>& s2) const {
    int n = static_cast<int>(s1.size());
    int m = static_cast<int>(s2.size());

    if (n == 0 && m == 0) return 0.0;
    if (n == 0 || m == 0) return std::numeric_limits<double>::infinity();

    // Memory optimization: let sequence B be the shorter sequence so the inner loop
    // and rolling row buffers only require O(min(N, M)) elements.
    const std::vector<double>& A = (n >= m) ? s1 : s2;
    const std::vector<double>& B = (n >= m) ? s2 : s1;
    int lenA = static_cast<int>(A.size());
    int lenB = static_cast<int>(B.size());

    const double INF = std::numeric_limits<double>::infinity();

    // Two rolling rows of size lenB + 1
    std::vector<double> prevRow(lenB + 1, INF);
    std::vector<double> currRow(lenB + 1, INF);

    prevRow[0] = 0.0;

    for (int i = 1; i <= lenA; ++i) {
        currRow[0] = INF;
        double a_val = A[i - 1];
        for (int j = 1; j <= lenB; ++j) {
            double cost = std::abs(a_val - B[j - 1]);
            double minPrev = std::min({
                prevRow[j],      // insertion
                currRow[j - 1],  // deletion
                prevRow[j - 1]   // diagonal match
            });
            currRow[j] = cost + minPrev;
        }
        prevRow.swap(currRow);
    }

    return prevRow[lenB];
}

const std::vector<std::vector<double>>& DPForecaster::getLastDPTable() const {
    return lastDPTable;
}

const std::vector<TopKMatch>& DPForecaster::getLastTopMatches() const {
    return lastTopMatches;
}

std::vector<TopKMatch> DPForecaster::findTopKMatches(
    const std::vector<double>& historicalPrices,
    const std::vector<double>& queryPattern,
    int k
) {
    std::vector<TopKMatch> matches;
    int totalPoints = static_cast<int>(historicalPrices.size());
    int qLen = static_cast<int>(queryPattern.size());

    if (qLen == 0 || totalPoints < qLen || k <= 0) {
        return matches;
    }

    std::vector<double> normQuery = zNormalize(queryPattern);

    // Candidate window length: matches windowSize if valid, else query length
    int candidateLen = (windowSize > 0 && windowSize <= totalPoints) ? windowSize : qLen;
    int searchEnd = totalPoints - candidateLen;
    if (searchEnd < 0) return matches;

    struct CandidateScore {
        int startIndex;
        int endIndex;
        double distance;
    };
    std::vector<CandidateScore> scores;
    scores.reserve(searchEnd + 1);

    for (int i = 0; i <= searchEnd; ++i) {
        std::vector<double> candidatePattern(
            historicalPrices.begin() + i,
            historicalPrices.begin() + i + candidateLen
        );
        std::vector<double> normCandidate = zNormalize(candidatePattern);

        // Compute DTW distance (handles different sequence lengths correctly)
        double dist = computeDTWOptimized(normQuery, normCandidate);
        scores.push_back({i, i + candidateLen - 1, dist});
    }

    if (scores.empty()) return matches;

    // Sort by ascending distance (most similar first)
    std::sort(scores.begin(), scores.end(), [](const CandidateScore& a, const CandidateScore& b) {
        return a.distance < b.distance;
    });

    int actualK = std::min(k, static_cast<int>(scores.size()));
    double totalWeight = 0.0;
    matches.resize(actualK);

    for (int i = 0; i < actualK; ++i) {
        matches[i].startIndex = scores[i].startIndex;
        matches[i].endIndex = scores[i].endIndex;
        matches[i].distance = scores[i].distance;
        double rawW = 1.0 / (scores[i].distance + 1e-4);
        matches[i].weight = rawW;
        totalWeight += rawW;
    }

    for (int i = 0; i < actualK; ++i) {
        matches[i].weight /= totalWeight;
    }

    lastTopMatches = matches;
    return matches;
}

ForecastResult DPForecaster::forecast(const std::vector<double>& historicalPrices) {
    ForecastResult result;
    int totalPoints = static_cast<int>(historicalPrices.size());

    if (windowSize <= 0 || forecastHorizon <= 0 || kNearest <= 0) {
        std::cerr << "[Error] Invalid forecasting parameters. Window: " << windowSize
                  << ", Horizon: " << forecastHorizon << ", kNearest: " << kNearest << std::endl;
        return result;
    }

    if (totalPoints < windowSize + forecastHorizon) {
        std::cerr << "[Error] Not enough data points to forecast. Required: "
                  << (windowSize + forecastHorizon) << ", Available: " << totalPoints << std::endl;
        return result;
    }

    // Target query pattern: the most recent `windowSize` prices
    std::vector<double> currentPattern(
        historicalPrices.end() - windowSize,
        historicalPrices.end()
    );
    std::vector<double> normCurrent = zNormalize(currentPattern);

    // Search historical subsequences of length `windowSize`
    // We cannot use segments that overlap with future horizons of the query pattern
    int searchEnd = totalPoints - windowSize - forecastHorizon;

    struct MatchCandidate {
        int startIndex;
        int endIndex;
        double distance;
    };
    std::vector<MatchCandidate> candidates;
    candidates.reserve(searchEnd + 1);

    for (int i = 0; i <= searchEnd; ++i) {
        std::vector<double> candidatePattern(
            historicalPrices.begin() + i,
            historicalPrices.begin() + i + windowSize
        );
        std::vector<double> normCandidate = zNormalize(candidatePattern);

        // Use memory-optimized DTW with O(min(N, M)) memory footprint
        double dtwDist = computeDTWOptimized(normCurrent, normCandidate);
        candidates.push_back({i, i + windowSize - 1, dtwDist});
    }

    if (candidates.empty()) {
        std::cerr << "[Error] No candidate subsequences available for matching." << std::endl;
        return result;
    }

    // Sort candidate patterns by ascending DTW distance
    std::sort(candidates.begin(), candidates.end(), [](const MatchCandidate& a, const MatchCandidate& b) {
        return a.distance < b.distance;
    });

    int k = std::min(kNearest, static_cast<int>(candidates.size()));
    result.matchedHistoricalStartIndex = candidates[0].startIndex;
    result.matchedHistoricalEndIndex = candidates[0].endIndex;
    result.dtwDistance = candidates[0].distance;

    // Weight candidate projections using inverse DTW distance
    double totalWeight = 0.0;
    lastTopMatches.resize(k);
    for (int i = 0; i < k; ++i) {
        double rawW = 1.0 / (candidates[i].distance + 1e-4);
        lastTopMatches[i] = TopKMatch(candidates[i].startIndex, candidates[i].endIndex, candidates[i].distance, rawW);
        totalWeight += rawW;
    }
    for (int i = 0; i < k; ++i) {
        lastTopMatches[i].weight /= totalWeight;
    }

    // Populate lastDPTable with the best matching pattern for DAA inspection
    std::vector<double> bestCandidatePattern(
        historicalPrices.begin() + candidates[0].startIndex,
        historicalPrices.begin() + candidates[0].startIndex + windowSize
    );
    computeDTW(normCurrent, zNormalize(bestCandidatePattern));

    double currentPrice = historicalPrices.back();
    result.predictedPrices.assign(forecastHorizon, 0.0);

    for (int step = 1; step <= forecastHorizon; ++step) {
        double weightedChange = 0.0;
        for (int i = 0; i < k; ++i) {
            int histBaseIdx = lastTopMatches[i].endIndex;
            int histFutureIdx = histBaseIdx + step;

            double histBasePrice = historicalPrices[histBaseIdx];
            double histFuturePrice = historicalPrices[histFutureIdx];

            // Percentage return seen in that historical regime
            double relativeReturn = (histFuturePrice - histBasePrice) / histBasePrice;
            weightedChange += lastTopMatches[i].weight * relativeReturn;
        }

        // Project onto current price
        result.predictedPrices[step - 1] = currentPrice * (1.0 + weightedChange);
    }

    return result;
}

ForecastResult DPForecaster::backtest(const std::vector<double>& allPrices, int testSize) {
    ForecastResult combinedResult;
    int total = static_cast<int>(allPrices.size());

    if (testSize <= 0) {
        std::cerr << "[Error] testSize must be positive, found: " << testSize << std::endl;
        return combinedResult;
    }

    if (total < windowSize + forecastHorizon + testSize) {
        std::cerr << "[Error] Not enough data for backtesting with testSize = " << testSize << std::endl;
        return combinedResult;
    }

    int trainEnd = total - testSize;
    std::vector<double> trainData(allPrices.begin(), allPrices.begin() + trainEnd);

    // Iteratively forecast using rolling window or multi-step horizon
    int stepsToPredict = std::min(testSize, forecastHorizon);
    int originalHorizon = this->forecastHorizon;
    this->setForecastHorizon(stepsToPredict);

    ForecastResult res = forecast(trainData);
    this->setForecastHorizon(originalHorizon);

    if (res.predictedPrices.empty()) {
        return combinedResult;
    }

    res.actualPrices.assign(allPrices.begin() + trainEnd, allPrices.begin() + trainEnd + stepsToPredict);

    return res;
}
