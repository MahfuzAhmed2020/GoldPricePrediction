package com.gold.prediction.training;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class XGBoostPriceChangeModelTest {
    @Test void trainsAndPredictsWithNativeRuntime()throws Exception{
        assertTrue(XGBoostPriceChangeModel.available(),"XGBoost4J must be on the Maven classpath");
        double[][] x=new double[30][5];double[] y=new double[30];
        for(int i=0;i<x.length;i++){for(int j=0;j<5;j++)x[i][j]=(i+j)/30.0;y[i]=i/300.0;}
        try(var model=XGBoostPriceChangeModel.fit(x,y)){
            double prediction=model.predict(x[0]);
            assertTrue(Double.isFinite(prediction));
            var bytes=new java.io.ByteArrayOutputStream();
            try(var out=new java.io.ObjectOutputStream(bytes)){out.writeObject(model);}
            try(var in=new java.io.ObjectInputStream(new java.io.ByteArrayInputStream(bytes.toByteArray()));
                var restored=(PriceChangeModelFactory.PriceChangePredictor)in.readObject()){
                assertEquals(prediction,restored.predict(x[0]),1e-8);
            }
        }
    }
}
