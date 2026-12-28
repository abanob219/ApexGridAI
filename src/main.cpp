#include "apexgrid/engine.hpp"
#include "apexgrid/real_data.hpp"
#include "apexgrid/snapshot.hpp"
#include <sstream>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <cmath>
#include <limits>
static int integer(const std::string&s){std::size_t idx=0;int n=std::stoi(s,&idx);if(idx!=s.size())throw std::invalid_argument("invalid integer");return n;}
static double floating(const std::string&s){std::size_t idx=0;double n=std::stod(s,&idx);if(idx!=s.size()||!std::isfinite(n))throw std::invalid_argument("invalid numeric value");return n;}
int main(int argc,char**argv){
    try{
        if(argc<2||std::string(argv[1])=="--help"){std::cout<<"ApexGridAI native operations intelligence\ntrain --seed N --buildings N --days N --trees N --output PATH --model-output PATH\nsimulate --seed N --buildings N --days N --day N --scenario cost|carbon|peak|tight --carbon-weight N --grid-cap N\nbenchmark-real --input PATH --output PATH --seed N --trees N --horizon-steps N\npredict --model PATH --features comma,separated,16,values\npredict-batch --model PATH --input FEATURE_CSV\n";return argc<2?1:0;}
        std::string cmd=argv[1];if(cmd!="train"&&cmd!="simulate"&&cmd!="benchmark-real"&&cmd!="predict"&&cmd!="predict-batch")throw std::invalid_argument("unknown command");std::map<std::string,std::string>a;
        const std::set<std::string> valid=cmd=="predict-batch"?std::set<std::string>{"--model","--input"}:cmd=="predict"?std::set<std::string>{"--model","--features"}:cmd=="benchmark-real"?std::set<std::string>{"--input","--output","--seed","--trees","--horizon-steps"}:cmd=="train"?std::set<std::string>{"--seed","--buildings","--days","--trees","--output","--model-output"}:std::set<std::string>{"--seed","--buildings","--days","--day","--scenario","--carbon-weight","--grid-cap"};
        for(int i=2;i<argc;){std::string k=argv[i++];if(i>=argc||!valid.count(k)||a.count(k))throw std::invalid_argument("invalid or duplicate option "+k);a[k]=argv[i++];}
        auto opt=[&](const std::string&k,int d){return a.count(k)?integer(a[k]):d;};apex::Config cfg;int seed=opt("--seed",42);if(seed<0)throw std::invalid_argument("nonnegative seed");cfg.seed=static_cast<unsigned>(seed);cfg.days=opt("--days",365);cfg.buildings=opt("--buildings",12);cfg.validate();
        if(cmd=="predict"){if(!a.count("--model")||!a.count("--features"))throw std::invalid_argument("predict needs --model and --features");std::ifstream in(a["--model"],std::ios::binary);if(!in)throw std::runtime_error("cannot open snapshot");std::istringstream fields(a["--features"]);std::string s;apex::Vec x;while(std::getline(fields,s,','))x.push_back(floating(s));std::string name;double out=apex::snapshot_forecast(in,x,&name);std::cout<<"{\"model\":\""<<name<<"\",\"predicted_kw\":"<<std::setprecision(10)<<out<<",\"scope\":\"experimental synthetic-building feature schema; not live facility control\"}\n";}
        else if(cmd=="predict-batch"){
            if(!a.count("--model")||!a.count("--input"))throw std::invalid_argument("predict-batch needs --model and --input");
            std::ifstream model_file(a["--model"],std::ios::binary),input(a["--input"]);
            if(!model_file||!input)throw std::runtime_error("cannot open batch files");
            auto model=apex::SnapshotModel::load(model_file);apex::Vec predictions;std::string line;
            while(std::getline(input,line)){
                if(line.size()>8192||predictions.size()>=200000)throw std::invalid_argument("batch limit (200000 rows, 8192 bytes per row)");
                if(line.empty())throw std::invalid_argument("empty batch row");
                std::istringstream fields(line);std::string field;apex::Vec features;
                while(std::getline(fields,field,',')){if(features.size()>=16)throw std::invalid_argument("expected 16 features");if(!field.empty()&&field.back()=='\r')field.pop_back();features.push_back(floating(field));}
                if(line.back()==',')throw std::invalid_argument("trailing comma in batch");
                predictions.push_back(model.predict(features));
            }
            if(predictions.empty())throw std::invalid_argument("empty batch");
            std::cout<<"{\"model\":\""<<model.name()<<"\",\"rows\":"<<predictions.size()<<",\"predicted_kw\":[";
            for(std::size_t i=0;i<predictions.size();++i){if(i)std::cout<<',';std::cout<<std::setprecision(10)<<predictions[i];}
            std::cout<<"]}\n";
        }
        else if(cmd=="benchmark-real"){if(!a.count("--input"))throw std::invalid_argument("benchmark-real requires --input");std::ifstream in(a["--input"]);if(!in)throw std::runtime_error("cannot open input CSV");int trees=opt("--trees",65);if(trees<10||trees>150)throw std::invalid_argument("trees 10–150");if(a.count("--output")){std::ofstream out(a["--output"]);if(!out)throw std::runtime_error("cannot open output");apex::real_benchmark(in,out,cfg.seed,trees,opt("--horizon-steps",4));if(!out)throw std::runtime_error("write failed");}else apex::real_benchmark(in,std::cout,cfg.seed,trees,opt("--horizon-steps",4));}
        else if(cmd=="train"){std::ofstream snapshot;std::ostream* model=nullptr;if(a.count("--model-output")){snapshot.open(a["--model-output"],std::ios::binary);if(!snapshot)throw std::runtime_error("cannot open model output");model=&snapshot;}int trees=opt("--trees",65);if(trees<10||trees>150)throw std::invalid_argument("trees 10–150");if(a.count("--output")){std::ofstream out(a["--output"]);if(!out)throw std::runtime_error("cannot open output");apex::train_report(cfg,out,trees,model);if(!out)throw std::runtime_error("write failed");}else apex::train_report(cfg,std::cout,trees,model);}
        else{auto scenario=a.count("--scenario")?a["--scenario"]:"cost";double weight=a.count("--carbon-weight")?floating(a["--carbon-weight"]):-1;double cap=a.count("--grid-cap")?floating(a["--grid-cap"]):0;if(weight<-1||cap<0)throw std::invalid_argument("nonnegative controls");apex::simulation_report(cfg,scenario,opt("--day",cfg.days-1),std::cout,weight,cap);}
        return 0;
    }catch(const std::exception&e){std::cerr<<"ApexGridAI error: "<<e.what()<<'\n';return 2;}
}
