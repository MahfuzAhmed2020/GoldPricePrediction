package com.gold.prediction.training;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
import java.nio.file.*;
class GoldPriceForecastEngineTest {
    @Test void keepsLatestHundredYears()throws Exception{
        Path annual=Files.createTempFile("gold-century-", ".csv");
        Path monthly=Files.createTempFile("gold-century-monthly-", ".csv");
        try{
            StringBuilder a=new StringBuilder("Date,Price\n"),m=new StringBuilder("Date,Price\n");
            for(int year=1900;year<=2005;year++){
                a.append(year).append(",100\n");
                for(int month=1;month<=12;month++)m.append(java.time.YearMonth.of(year,month)).append(",100\n");
            }
            Files.writeString(annual,a);Files.writeString(monthly,m);
            var years=GoldPriceDataLoader.read(annual,false).points();
            assertEquals(100,years.size());assertEquals("1906",years.getFirst().date());assertEquals("2005",years.getLast().date());
            var months=GoldPriceDataLoader.read(monthly,true).points();
            assertEquals(1200,months.size());assertEquals("1906-01",months.getFirst().date());assertEquals("2005-12",months.getLast().date());
            Files.writeString(monthly,m.toString().replace("1950-06,100\n",""));
            assertThrows(java.io.IOException.class,()->GoldPriceDataLoader.read(monthly,true));
        }finally{Files.deleteIfExists(annual);Files.deleteIfExists(monthly);}
    }
    @Test void finiteForecastAndReload()throws Exception{
        GoldPriceForecastEngine e=new GoldPriceForecastEngine();var data=GoldPriceDataLoader.read(Path.of("data/raw/gold_annual.csv"),false);var s=e.train(data);assertEquals(50,s.records());assertTrue(s.metrics().size()>=5);var p=e.predict(2027,"auto");assertTrue(p.price()>0&&Double.isFinite(p.price()));assertEquals("USD/g",p.unit());
        assertEquals(124.816/31.1034768,data.points().getFirst().price(),1e-8);
        assertEquals(data.points().getLast().price(),e.predict(2027,"Random Walk").price(),1e-8);
        assertEquals(data.points(),e.history());assertThrows(IllegalArgumentException.class,()->e.predict(1976,"auto"));
        // Reload against the active dataset (annual unless monthly data has been downloaded).
        if(!Files.exists(Path.of("data/raw/gold_monthly.csv"))){GoldPriceForecastEngine reload=new GoldPriceForecastEngine();reload.loadOrTrain();assertEquals(p.price(),reload.predict(2027,"auto").price(),1e-8);}
    }
}

