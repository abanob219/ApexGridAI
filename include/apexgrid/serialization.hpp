#pragma once
#include "data.hpp"
#include <istream>
#include <ostream>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include <string>
#include <limits>
namespace apex::serial {
inline void expect(std::istream&in,const std::string&tag){std::string s;if(!(in>>s)||s!=tag)throw std::invalid_argument("snapshot tag: "+tag);}
inline int count(std::istream&in,int low,int high){int n;if(!(in>>n)||n<low||n>high)throw std::invalid_argument("snapshot count");return n;}
inline double number(std::istream&in){double x;if(!(in>>x)||!std::isfinite(x)||std::abs(x)>1e16)throw std::invalid_argument("snapshot number");return x;}
inline Vec vec(std::istream&in,std::size_t n){Vec v;v.reserve(n);for(std::size_t i=0;i<n;++i)v.push_back(number(in));return v;}
inline void vec(std::ostream&out,const Vec&v){for(double a:v)out<<std::setprecision(17)<<a<<" ";out<<"\n";}
inline void scale_valid(const Vec&v){for(double x:v)if(x<=0||!std::isfinite(x))throw std::invalid_argument("snapshot scale");}
}
