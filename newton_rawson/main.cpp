#include <autodiff/reverse/var.hpp>
#include <autodiff/reverse/var/eigen.hpp>
#include <iostream>
#include <Eigen/LU>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <iomanip>
#include <functional>
#include <chrono>
#include <Eigen/Cholesky>


using namespace autodiff;

var f1(const ArrayXvar& x) {
    return x[0] * x[0] + 2 * x[0] * x[1] + 3 * x[1] * x[1] + 5 * x[2] * x[2];
}

var f(const ArrayXvar& x) {
    return x[0] * x[0] * x[0] * x[0] + 2 * x[0] * x[0] + 2 * x[0] * x[1] + 3 * x[1] * x[1];
}

using ObjectiveFunction = std::function<double(double)>;

struct DataPoint {
    std::vector<double> Point;
    double val;

    void PrintPoint() {
        for (size_t i = 0; i < Point.size(); ++i) {


            std::cout << "[ " << Point[i] << " ] \n";
        }
    }

    void PrintResult() {
        std::cout << "Value: " << val << "\n";
    }
};

struct DirectionData {
    std::vector<double> direction;
    std::vector<double> Gradient;
};

DirectionData getDirection(const std::vector<double>& currentPoint) {
    ArrayXvar x(currentPoint.size());

    for (size_t i = 0; i < currentPoint.size(); ++i) {
        x[i] = currentPoint[i];
    }

    var currentVal = f(x);

    Eigen::VectorXd g;
    Eigen::MatrixXd H = hessian(currentVal, x, g);

    Eigen::LLT<Eigen::MatrixXd> llt(H);  // Разложение Холецкого для проверки положительной определённости матрицы
    // H = L * L(transpose), где L - Нижняя треугольная матрица с положительными по диагонали


    std::vector<double> dirVar;
    std::vector<double> gradient;


    if (llt.info() == Eigen::Success) {

        H = H.inverse();

        for (size_t i = 0; i < g.size(); ++i) {
            double currentDir = 0;
            for (size_t j = 0; j < g.size(); ++j) {
                currentDir += H(i, j) * g(j);
           }
           dirVar.push_back(currentDir);
        }

    } else {
        for (size_t i = 0; i < g.size(); ++i) {
            dirVar.push_back(g(i));
            
        }
        
    }

    for (size_t i = 0; i < g.size(); ++i) {            
            gradient.push_back(g[i]);
    }
    
    return {
        dirVar,
        gradient
    };
}

DataPoint getNewPoint(const std::vector<double>& currentPoint,
    const std::vector<double>& currentDir, double t) {
    ArrayXvar x(currentPoint.size());
    
    std::vector<double> result;
    
    for (size_t i = 0; i < currentPoint.size(); ++i) {
        double val = currentPoint[i] - currentDir[i] * t;
        result.push_back(val);
        x[i] = result[i];
    }

    var newVal = f(x);
    return {
        result,
        static_cast<double>(newVal)
    };

}

struct SvenResult {
    double leftBound;
    double rightBound;

    double elapsedTimeMs;

    void print(std::ostream& os = std::cout, int precision = 6) const {
        const std::string line = "+------------------+--------------------+";
        
        os << line << "\n"
           << "|        Swann's Method Results         |\n"
           << line << "\n"
           << "| Left Bound       | " << std::setw(18) << std::fixed << std::setprecision(precision) << leftBound << " |\n"
           << "| Right Bound      | " << std::setw(18) << std::fixed << std::setprecision(precision) << rightBound << " |\n"
           << "| Interval Length  | " << std::setw(18) << std::fixed << std::setprecision(precision) << (rightBound - leftBound) << " |\n"
           << line << "\n"
           << "| Elapsed Time(ms) | " << std::setw(18) << std::fixed << std::setprecision(3) << elapsedTimeMs << " |\n"
           << line << "\n";
    }
};

SvenResult sven(const ObjectiveFunction& targetFunction, double x0, double step) {
    auto start = std::chrono::steady_clock::now();

    double x0Value = targetFunction(x0);

    double leftPoint = x0 - step;
    double rightPoint = x0 + step;

    double leftValue = targetFunction(leftPoint);
    double rightValue = targetFunction(rightPoint);

    if (leftValue <= x0Value && rightValue <= x0Value) {
        throw std::invalid_argument("Func is not unimodal with minimum!");
    } 

    if (leftValue >= x0Value && rightValue >= x0Value) {
        auto end = std::chrono::steady_clock::now();
        double time = std::chrono::duration<double, std::milli>(end - start).count();
        return SvenResult{
            leftPoint,
            rightPoint,
            time
        };
    }
    double previousX;
    double previousValue;

    bool goLeft = true;

    if (rightValue < x0Value ) { 
        goLeft = false;
        previousX = rightPoint;
        previousValue = rightValue;
    } else {
        previousX = leftPoint;
        previousValue = leftValue;
    }
    
    double nextX = 0;
    double nextValue;

    int k = 1;

    while (true) {
        if (goLeft) {
            nextX = previousX - pow(2, k++) * step;
            nextValue = targetFunction(nextX);

            if (previousValue <= nextValue) {
                break;
            }

            
        } else {
            nextX = previousX + pow(2, k++) * step;
            nextValue = targetFunction(nextX);
            
            if (previousValue <= nextValue) {
                break;
            }
        }
        previousX = nextX;
        previousValue = nextValue;
    }

    auto end = std::chrono::steady_clock::now();
    double time = std::chrono::duration<double, std::milli>(end - start).count();

    if (goLeft) {
        return SvenResult{
            nextX,
            previousX,
            time
        };
    }

    return SvenResult{
        previousX,
        nextX,
        time
    };
}

struct OptimizationResult
{
    double xMin;
    double fMin;

    double leftBound;
    double rightBound;

    int iterations;
    int functionEvaluations;
 
    double elapsedTimeMs;
};

OptimizationResult dichotomy(
    const ObjectiveFunction& targetFunction,
    double a,
    double b,
    double epsilon
) {
    if (!(a < b)) {
        throw std::invalid_argument("Invalid interval!");
    }

    if (!(epsilon > 0)) {
        throw std::invalid_argument("Epsilon must be positive!");
    }

    int functionEvaluations = 0;
    int iterations = 0;

    double delta = 0.2 * epsilon;

    auto start = std::chrono::steady_clock::now();

    while (b - a > epsilon) {
        double xMid = (b + a) / 2;
        double x1 = xMid - delta;
        double x2 = xMid + delta;
        
        double f1 = targetFunction(x1);
        ++functionEvaluations;

        double f2 = targetFunction(x2);
        ++functionEvaluations;


        if (f1 > f2) {
            a = x1;
        } else if (f2 > f1) {
            b = x2;
        } else {
            a = x1;
            b = x2;
        }

        ++iterations;
    }

    double xMidFinal = (a + b) / 2;
    double fFinal = targetFunction(xMidFinal);
    ++functionEvaluations;
        
    auto end = std::chrono::steady_clock::now();
    double elapsedTimeMs = std::chrono::duration<double, std::milli>(end - start).count(); 

    return OptimizationResult{
        xMidFinal,
        fFinal,
        a,
        b,
        iterations,
        functionEvaluations,
        elapsedTimeMs
    };
}

double getEuclideanNorm(const std::vector<double>& gradient) {
    double result = 0;
    for (size_t i = 0; i < gradient.size(); ++i) {
        result += gradient[i] * gradient[i];
    }
    return std::sqrt(result);
}

double tooLessDelta(const std::vector<double>& initialPoint, const std::vector<double>& otherPoint) {
    std::vector<double> result;
    for (size_t i = 0; i < initialPoint.size(); ++i) {
        result.push_back(initialPoint[i] - otherPoint[i]);
    }
    return getEuclideanNorm(result);
}

int main() {

    double epsilon = 0.001;
    double epsilon2 = 0.001;

    std::vector<double> initialPoint = {-1.0, 3.0};

    std::vector<double> currentPoint = initialPoint;

    for (size_t i = 0; i < initialPoint.size(); ++i) {
        std::cout << "[ " << initialPoint[i] << " ] \n";
    }

    DirectionData currentDirection = getDirection(currentPoint);
    DataPoint currentDataPoint =  getNewPoint(currentPoint, currentDirection.direction, 0);

    bool stopByCondition = getEuclideanNorm(getDirection(currentDataPoint.Point).Gradient) < epsilon;

    bool smallMove = false;
    bool smallMoveVal = false;
    size_t countSmall = 0;

    double seedStep = 0;
    double stepStep = 0.1;

    size_t iterations = 0;

    while (!stopByCondition && iterations < 1000 && countSmall < 2) {
        ++iterations;

        currentDirection = getDirection(currentPoint);
        currentDataPoint =  getNewPoint(currentPoint, currentDirection.direction, 0);
        double previousVal = currentDataPoint.val;
        currentPoint = currentDataPoint.Point;

        
        auto phi = [currentPoint, currentDirection](double t) { 
            return getNewPoint(currentPoint, currentDirection.direction, t).val;
        };
        
        SvenResult minInterval = sven(phi, seedStep, stepStep);
        
        OptimizationResult step = dichotomy(phi, minInterval.leftBound, minInterval.rightBound, 0.001);
        
        currentDataPoint = getNewPoint(currentPoint, currentDirection.direction, step.xMin);

        smallMove = tooLessDelta(currentPoint, currentDataPoint.Point) < epsilon2;
        smallMoveVal = std::abs(currentDataPoint.val - previousVal) < epsilon2;

        if (smallMove && smallMoveVal) {
            ++countSmall;
        } else if (countSmall == 1 && !(smallMove && smallMoveVal)) {
            countSmall = 0;
        } else {

        }


        currentPoint = currentDataPoint.Point;

        
        stopByCondition = getEuclideanNorm(getDirection(currentDataPoint.Point).Gradient) <= epsilon;
    } 

    std::cout << "--- Оптимизация завершена ---\n";
    std::cout << "Выполнено итераций: " << iterations << "\n";
    std::cout << "Причина остановки: ";

    if (stopByCondition) {
        std::cout << "выполнен основной критерий останова (достигнута заданная точность в градиенте).\n";
    } else if (iterations >= 1000) {
        std::cout << "превышен лимит итераций (достигнуто максимальное значение 1000).\n";
    } else if (countSmall >= 2) {
        std::cout << "малое изменение функции/аргумента повторилось 2 раза подряд (countSmall == " << countSmall << ").\n";
    } else {
        std::cout << "выход из цикла по другой причине (например, через break).\n";
    }
    

    std::cout << "Final\n";
    currentDataPoint.PrintPoint();
    currentDataPoint.PrintResult();


    


    return 0;
}





