#include <iostream>
#include <vector>
#include <functional>
#include <stdexcept>
#include <cstddef>
#include <chrono>
#include <iomanip>

using Point = std::vector<double>;

using ObjectiveFunction = std::function<double(const Point&)>;

struct OptimizationResult
{
    Point xMin;
    double fMin;

    int iterations;
    int functionEvaluations;

    double elapsedTimeMs;
};

double someFun(const Point& x) {
    return (x[0] - 2) * (x[0] - 2)  + (x[1]+ 1) * (x[1]+ 1) + (x[2] - 3) * (x[2] - 3);
}

void exploratorySearch(
    Point& candidate,
    const Point& steps,
    const ObjectiveFunction& f
) {
    if (candidate.size() != steps.size()) {
        throw std::invalid_argument("Point and steps must be == size!");
    }

    for (std::size_t i = 0; i < candidate.size(); ++i) {
        double oldCoordinate = candidate[i];
        double oldValue = f(candidate);

        candidate[i] += steps[i];

        if (!(f(candidate) < oldValue)) {
            candidate[i] -= 2.0 * steps[i];

            if (!(f(candidate) < oldValue)) {
                candidate[i] = oldCoordinate;
            }
        }
    }
}

bool allStepsLessThanEpsilon(
    const Point& steps,
    double epsilon
) {
    for (double step : steps) {
        if (step > epsilon) {
            return false;
        }
    }

    return true;
}

Point getPatternPoint(
    const Point& oldBasePoint,
    const Point& newBasePoint,
    double lambda
) {
    Point patternPoint = newBasePoint;

    for (std::size_t i = 0; i < patternPoint.size(); ++i) {
        patternPoint[i] += lambda * (newBasePoint[i] - oldBasePoint[i]);
    }
    return patternPoint;
}

OptimizationResult hookJeeves(
    const Point& initialPoint,
    const Point& initialSteps,
    const ObjectiveFunction& f,
    double lambda,
    double alpha,
    double epsilon
) {
    if (initialPoint.empty()) {
        throw std::invalid_argument("Initial point cannot be empty!");
    }

    if (initialPoint.size() != initialSteps.size()) {
        throw std::invalid_argument("Point and steps must have equal sizes!");
    }

    if (!(epsilon > 0.0)) {
        throw std::invalid_argument("Epsilon must be positive!");
    }

    if (!(alpha > 1.0)) {
        throw std::invalid_argument("Alpha must be greater than 1!");
    }

    if (!(lambda > 0.0)) {
        throw std::invalid_argument("Lambda must be positive!");
    }

    for (double step : initialSteps) {
        if (!(step > 0.0) || (step < epsilon)) {
            throw std::invalid_argument("All steps must be positive and greater than epsilon!");
        }
    }

    Point steps = initialSteps;
    Point basePoint = initialPoint;
    Point candidate = basePoint;

    int iterations = 0;
    int functionEvaluations = 0;

    ObjectiveFunction countedF = [&f, &functionEvaluations](const Point& x) {
        ++functionEvaluations;
        return f(x);
    };

    auto start = std::chrono::steady_clock::now();

    double baseValue = countedF(basePoint);

    while (true) {
        candidate = basePoint;
        
        ++iterations;
        exploratorySearch(candidate, steps, countedF);

        double candidateValue = countedF(candidate);

        if (candidateValue < baseValue) {
            Point previousBasePoint = basePoint;
            basePoint = candidate;
            baseValue = candidateValue;
            while (true) {                  
                candidate = getPatternPoint(
                    previousBasePoint,
                    basePoint,
                    lambda
                );
                
                ++iterations;
                exploratorySearch(candidate, steps, countedF);
                
                candidateValue = countedF(candidate);
                
                if (candidateValue < baseValue) {
                    previousBasePoint = basePoint;

                    basePoint = candidate;
                    baseValue = candidateValue;
                    
                    continue;
                } else {
                    break;
                }
            }
        }

        if (allStepsLessThanEpsilon(steps, epsilon)) {
            break;
        }

        for (std::size_t i = 0; i < steps.size(); ++i) {
            if (steps[i] > epsilon) {
                steps[i] /= alpha;
            }
        }
    }

    auto end = std::chrono::steady_clock::now();

    double elapsedTimeMs =
        std::chrono::duration<double, std::milli>(
            end - start
        ).count();

    return {
        basePoint,
        baseValue,
        iterations,
        functionEvaluations,
        elapsedTimeMs
    };
}

int main() {
    Point initialPoint = {30.0, 30.0, 30.0};
    Point steps = {0.2, 0.2, 0.2};

    OptimizationResult result = hookJeeves(
        initialPoint,
        steps,
        someFun,
        1.0,    // lambda
        2.0,    // alpha
        0.0001    // epsilon
    );

    std::cout << std::fixed << std::setprecision(8);

    std::cout << "Minimum point: (";

    for (std::size_t i = 0; i < result.xMin.size(); ++i) {
        std::cout << result.xMin[i];

        if (i + 1 < result.xMin.size()) {
            std::cout << ", ";
        }
    }

    std::cout << ")\n";

    std::cout << "Minimum value: "
              << result.fMin << "\n";

    std::cout << "Iterations: "
              << result.iterations << "\n";

    std::cout << "Function evaluations: "
              << result.functionEvaluations << "\n";

    std::cout << "Elapsed time: "
              << result.elapsedTimeMs << " ms\n";

    return 0;
}