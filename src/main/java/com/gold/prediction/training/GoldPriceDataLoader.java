package com.gold.prediction.training;
import java.nio.file.*;
import java.time.*;
import java.util.*;
import java.io.*;
import java.net.*;
import java.net.http.*;

// Loads and validates raw gold-price CSVs before supplying data to the forecasting engine.
public final class GoldPriceDataLoader {
    public static final int HISTORY_YEARS=100;
    public static final double GRAMS_PER_TROY_OUNCE=31.1034768;
    // Prices inside the application are USD per gram; raw CSV prices are USD per troy ounce.
    public record GoldPriceObservation(String date, double price) implements Serializable {}
    public record GoldPriceHistory(List<GoldPriceObservation> points, boolean monthly, String source) implements Serializable {
        public GoldPriceHistory { points=List.copyOf(points); }
    }
    public static final Path RAW=Path.of("data/raw");
    // Prefer downloaded monthly history; use annual history when no monthly file exists.
    public static GoldPriceHistory load() throws IOException {
        Path monthly=RAW.resolve("gold_monthly.csv");
        return Files.exists(monthly)?read(monthly,true):read(RAW.resolve("gold_annual.csv"),false);
    }
    public static GoldPriceHistory read(Path path,boolean monthly) throws IOException {
        // Sort dates chronologically before checking continuity and selecting the history window.
        TreeMap<String,Double> rows=new TreeMap<>();
        for(String line:Files.readAllLines(path)) {
            String[] a=line.trim().replace("\"", "").split(",",-1);
            if(a.length<2 || !a[0].matches(monthly?"\\d{4}-\\d{2}(-\\d{2})?":"\\d{4}")) continue;
            String date=monthly?a[0].substring(0,7):a[0];
            // Ignore the current incomplete month or year because its average is not final.
            if(monthly && !YearMonth.parse(date).isBefore(YearMonth.now(ZoneOffset.UTC)))continue;
            if(!monthly && Integer.parseInt(date)>=Year.now(ZoneOffset.UTC).getValue())continue;
            double p;
            try{p=Double.parseDouble(a[1]);}catch(NumberFormatException e){throw new IOException("Invalid price at "+date,e);}
            // Reject nonpositive, invalid or duplicate prices rather than training on corrupted data.
            if(!Double.isFinite(p)||p<=0||rows.putIfAbsent(date,p)!=null)throw new IOException("Invalid or duplicate observation: "+date);
        }
        if(rows.size()<(monthly?120:30))throw new IOException("Insufficient historical records in "+path);
        // Anchor the window to the newest completed observation in the source.
        String cutoff=monthly?YearMonth.parse(rows.lastKey()).minusYears(HISTORY_YEARS).plusMonths(1).toString():String.valueOf(Integer.parseInt(rows.lastKey())-HISTORY_YEARS+1);
        rows.headMap(cutoff).clear();
        String prev=null; List<GoldPriceObservation> points=new ArrayList<>();
        for(var row:rows.entrySet()){
            String d=row.getKey();
            if(prev!=null && !(monthly?YearMonth.parse(prev).plusMonths(1).toString():String.valueOf(Integer.parseInt(prev)+1)).equals(d))throw new IOException("Missing period after "+prev);
            // Convert once on load; training, predictions, charts and reports then share the same unit.
            points.add(new GoldPriceObservation(d,row.getValue()/GRAMS_PER_TROY_OUNCE));prev=d;
        }
        return new GoldPriceHistory(points,monthly,path.toString());
    }
    public static GoldPriceHistory downloadGold() throws IOException,InterruptedException {
        Files.createDirectories(RAW);
        Path tmp=Files.createTempFile(RAW,"gold-",".csv");
        try {
            fetch("https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv",tmp);
            // Validate the downloaded file before replacing the existing monthly dataset.
            read(tmp,true);
            Files.move(tmp,RAW.resolve("gold_monthly.csv"),StandardCopyOption.REPLACE_EXISTING);
            return load();
        }finally{Files.deleteIfExists(tmp);}
    }

    // Prefer HTTP/1.1 to avoid HTTP/2 RST_STREAM failures from download servers/proxies.
    // Retry temporary connection and server failures; only write a successful response.
    public static void fetch(String url,Path target)throws IOException,InterruptedException{
        var request=HttpRequest.newBuilder(URI.create(url)).timeout(Duration.ofSeconds(60))
                .header("User-Agent","GoldPrediction/1.0").GET().build();
        try(var client=HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(15)).followRedirects(HttpClient.Redirect.NORMAL).build()){
            IOException failure=null;
            for(int attempt=0;attempt<3;attempt++){
                HttpResponse<byte[]> response;
                try{response=client.send(request,HttpResponse.BodyHandlers.ofByteArray());}
                catch(IOException e){failure=e;if(attempt<2)Thread.sleep(500L*(attempt+1));continue;}
                int status=response.statusCode();
                if(status==200){Files.write(target,response.body());return;}
                failure=new IOException("HTTP "+status+" from "+url);
                if(status!=429&&status<500)throw failure;
                if(attempt<2)Thread.sleep(500L*(attempt+1));
            }
            throw new IOException("Download failed after 3 attempts: "+url,failure);
        }
    }
    // A server error page must never replace a usable local indicator CSV.
    static void validateIndicator(Path path,String series)throws IOException{
        List<String> lines=Files.readAllLines(path);
        if(lines.isEmpty()||!lines.getFirst().replace("\"", "").trim().endsWith(","+series))
            throw new IOException("Unexpected FRED CSV for "+series);
        int observations=0;
        for(int i=1;i<lines.size();i++){
            String[] row=lines.get(i).replace("\"", "").split(",",-1);
            if(row.length!=2||!row[0].matches("\\d{4}-\\d{2}-\\d{2}"))throw new IOException("Invalid FRED row for "+series);
            if(row[1].isBlank()||row[1].equals("."))continue;
            try{LocalDate.parse(row[0]);if(!Double.isFinite(Double.parseDouble(row[1])))throw new NumberFormatException();}
            catch(RuntimeException e){throw new IOException("Invalid FRED observation for "+series,e);}
            observations++;
        }
        if(observations<24)throw new IOException("Insufficient FRED observations for "+series);
    }
    // Download and validate the four monthly series used by EconomicIndicatorFeatures.
    public static void downloadIndicators() throws IOException,InterruptedException {
        Files.createDirectories(RAW);
        Map<String,String> ids=EconomicIndicatorFeatures.SERIES;
        for(var entry:ids.entrySet()){
            Path tmp=Files.createTempFile(RAW,"indicator-",".csv");
            try{
                fetch("https://fred.stlouisfed.org/graph/fredgraph.csv?id="+entry.getValue(),tmp);
                validateIndicator(tmp,entry.getValue());
                Files.move(tmp,RAW.resolve(entry.getKey()+".csv"),StandardCopyOption.REPLACE_EXISTING);
            }finally{Files.deleteIfExists(tmp);}
        }
    }
}
