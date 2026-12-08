package com.gold.prediction.training;

import java.io.*;
import java.nio.file.*;
import java.time.*;
import java.util.*;

/** Aligns monthly FRED observations to gold prices with a two-month publication buffer. */
public record EconomicIndicatorFeatures(List<List<Double>> rows) implements Serializable {
    public static final int PUBLICATION_LAG_MONTHS=2;
    public static final Map<String,String> SERIES=Map.of(
            "inflation_cpi","CPIAUCSL","interest_rates","FEDFUNDS",
            "unemployment","UNRATE","treasury_yield","GS10");
    public EconomicIndicatorFeatures { rows=rows.stream().map(List::copyOf).toList(); }
    public boolean enabled(){return !rows.isEmpty();}
    // Forecasts beyond the observed gold history hold the last usable macro vector constant.
    public double[] at(int index){return enabled()?rows.get(Math.min(index,rows.size()-1)).stream().mapToDouble(Double::doubleValue).toArray():new double[0];}
    public record Prepared(GoldPriceDataLoader.GoldPriceHistory history,EconomicIndicatorFeatures indicators,String explanation){}

    static NavigableMap<YearMonth,Double> read(Path path,String series)throws IOException{
        GoldPriceDataLoader.validateIndicator(path,series);
        NavigableMap<YearMonth,Double> values=new TreeMap<>();
        for(String line:Files.readAllLines(path).subList(1,Files.readAllLines(path).size())){
            String[] row=line.replace("\"", "").split(",",-1);
            if(row[1].isBlank()||row[1].equals("."))continue;
            YearMonth month=YearMonth.from(LocalDate.parse(row[0]));
            double value=Double.parseDouble(row[1]);
            if(values.putIfAbsent(month,value)!=null)throw new IOException("Duplicate monthly observation in "+path);
            if(series.equals("CPIAUCSL")&&value<=0)throw new IOException("CPI must be positive");
        }
        return values;
    }
    private static Double known(NavigableMap<YearMonth,Double> values,YearMonth month){
        var entry=values.floorEntry(month);
        return entry==null||entry.getKey().isBefore(month.minusMonths(3))?null:entry.getValue();
    }
    public static Prepared prepare(GoldPriceDataLoader.GoldPriceHistory history)throws IOException{
        return prepare(history,GoldPriceDataLoader.RAW);
    }
    static Prepared prepare(GoldPriceDataLoader.GoldPriceHistory history,Path directory)throws IOException{
        EconomicIndicatorFeatures disabled=new EconomicIndicatorFeatures(List.of());
        if(!history.monthly())return new Prepared(history,disabled,"Economic indicators inactive for annual data; monthly gold history is required.");
        for(String name:SERIES.keySet())if(!Files.exists(directory.resolve(name+".csv")))
            return new Prepared(history,disabled,"Economic indicators inactive: download all four FRED series and retrain to enable them.");
        var cpi=read(directory.resolve("inflation_cpi.csv"),"CPIAUCSL");
        var funds=read(directory.resolve("interest_rates.csv"),"FEDFUNDS");
        var unemployment=read(directory.resolve("unemployment.csv"),"UNRATE");
        var yield=read(directory.resolve("treasury_yield.csv"),"GS10");
        List<GoldPriceDataLoader.GoldPriceObservation> points=new ArrayList<>();
        List<List<Double>> rows=new ArrayList<>();
        boolean started=false;
        for(var point:history.points()){
            YearMonth cutoff=YearMonth.parse(point.date()).minusMonths(PUBLICATION_LAG_MONTHS);
            Double currentCpi=known(cpi,cutoff),pastCpi=known(cpi,cutoff.minusMonths(12));
            Double rate=known(funds,cutoff),jobless=known(unemployment,cutoff),bond=known(yield,cutoff);
            if(currentCpi==null||pastCpi==null||rate==null||jobless==null||bond==null){
                if(started)throw new IOException("Missing or stale economic indicators for gold month "+point.date()+"; refresh all FRED data before retraining.");
                continue;
            }
            started=true;points.add(point);
            rows.add(List.of((currentCpi/pastCpi-1)*100,rate,jobless,bond));
        }
        if(points.size()<120)throw new IOException("At least 120 aligned gold/indicator months are required.");
        var aligned=new GoldPriceDataLoader.GoldPriceHistory(points,true,history.source());
        return new Prepared(aligned,new EconomicIndicatorFeatures(rows),
                "Economic inputs active: CPI year-over-year inflation, federal funds rate, unemployment and 10-year Treasury yield. Training uses overlapping history from "+points.getFirst().date()+" with a two-month publication buffer. FRED values may be revised; evaluation is not a real-time vintage backtest. Future indicators are held constant at their last usable values.");
    }
}
